"""Pure-CPU Apple Silicon AGX Mach-O stack-spill & ``const device`` address-space guard.

Compiles Metal Shading Language (MSL) kernels via macOS's built-in ``Metal.framework``
(``MTLCreateSystemDefaultDevice`` + ``MTLComputePipelineState`` + ``MTLBinaryArchive``)
strictly on CPU with ZERO GPU command buffers and ZERO GPU lock acquisition.

For each kernel variant, ``fast-spill-guard`` performs a dual check:
  1. **Mach-O Field-14 Stack-Spill Audit (``device`` buffer harness):** Serializes the
     compiled AGX binary archive and parses ``__GPU_METADATA,__compute`` FlatBuffer
     ``field 14`` (exact per-thread stack spill bytes, 16 B aligned; calibrated against
     ``0 B``, ``1040 B``, and ``2064 B`` controls) plus ``staticThreadgroupMemoryLength``
     and ``maxTotalThreadsPerThreadgroup``.
  2. **``const device`` Constant-Buffer Guard (``constant`` buffer harness):** Re-compiles
     the front-end with read-only input buffers qualified as ``const constant T*`` —
     matching MLX's ``<= 4 KiB`` constant-buffer promotion — to catch latent address-space
     compile crashes (such as binding a ``const constant`` input to ``const device T*``).

IMPORTANT: This module MUST NOT import ``mlx`` at module import time; ``mlx.core`` is
imported lazily only inside repo kernel discovery/capture routines.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
from dataclasses import dataclass, field
import gc
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import platform
import re
import struct
import sys
import tempfile
import threading
import types
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Constants & Metal SDK Enumerations
# ---------------------------------------------------------------------------

_MTL_GPU_FAMILY_APPLE7 = 1007
_MTL_GPU_FAMILY_APPLE8 = 1008
_MTL_GPU_FAMILY_APPLE9 = 1009
_MTL_GPU_FAMILY_APPLE10 = 1010
_MTL_GPU_FAMILY_METAL3 = 5001
_MTL_GPU_FAMILY_METAL4 = 5002

_MTL_LANG_VERSION_4_0 = (4 << 16) + 0

_MTL_MATH_MODE: dict[str, int] = {
    "safe": 0,      # MTLMathModeSafe
    "relaxed": 1,   # MTLMathModeRelaxed
    "fast": 2,      # MTLMathModeFast
}

_GPU_GEN_ORDER: dict[str, int] = {
    "apple7": 7,
    "apple8": 8,
    "apple9": 9,
    "apple10": 10,
    "apple11": 11,
}

_TYPE_TEMPLATE_KEYS = frozenset({
    "T",
    "T_D",
    "T_Y",
    "T_X",
    "T_G",
    "InT",
    "OutT",
    "StateT",
    "StT",
    "StInT",
    "StOutT",
    "WeightT",
    "WgtT",
    "WT",
    "ScaleT",
    "AccT",
    "ACT",
    "IT",
    "OT",
    "DType",
    "ScalarT",
})

_BUILTIN_ATTRS: tuple[tuple[str, str, str], ...] = (
    ("thread_position_in_grid", "uint3", "thread_position_in_grid"),
    ("threadgroup_position_in_grid", "uint3", "threadgroup_position_in_grid"),
    ("thread_position_in_threadgroup", "uint3", "thread_position_in_threadgroup"),
    ("threads_per_threadgroup", "uint3", "threads_per_threadgroup"),
    ("threadgroups_per_grid", "uint3", "threadgroups_per_grid"),
    ("grid_size", "uint3", "threads_per_grid"),
    ("thread_index_in_simdgroup", "uint", "thread_index_in_simdgroup"),
    ("simdgroup_index_in_threadgroup", "uint", "simdgroup_index_in_threadgroup"),
    ("thread_index_in_threadgroup", "uint", "thread_index_in_threadgroup"),
    ("simdgroups_per_threadgroup", "uint", "simdgroups_per_threadgroup"),
)

# Synthetic calibrated positive/negative MSL controls (zero external dependencies)
SYNTHETIC_ZERO_SPILL_MSL = """\
#include <metal_stdlib>
using namespace metal;
kernel void ctrl_zero_spill(
    const device float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    out[tid] = a[tid] * 2.0f + 1.0f;
}
"""

SYNTHETIC_SPILL_1K_MSL = """\
#include <metal_stdlib>
using namespace metal;
kernel void ctrl_spill_1k(
    const device float* a [[buffer(0)]],
    const device int* idx [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    float buf[256];
    for (int i = 0; i < 256; ++i) {
        buf[i] = a[tid + i] * float(i + 1);
    }
    int k = idx[tid] & 255;
    float s = 0.0f;
    for (int i = 0; i < 64; ++i) {
        s += buf[(k + i * 7) & 255];
    }
    out[tid] = s;
}
"""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HostMetalInfo:
    """Host Apple Silicon Metal compiler metadata (queried purely via Metal.framework)."""

    available: bool
    device_name: str
    gpu_generation: str
    macos_version: str
    supports_metal4: bool
    supports_apple10_nax: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "device_name": self.device_name,
            "gpu_generation": self.gpu_generation,
            "macos_version": self.macos_version,
            "supports_metal4": self.supports_metal4,
            "supports_apple10_nax": self.supports_apple10_nax,
        }


@dataclass(frozen=True)
class AgxBinaryMetadata:
    """Parsed Apple AGX Mach-O binary archive metadata."""

    stack_spill_bytes: int | None
    text_bytes: int | None
    macho_count: int
    archive_bytes: int
    inner_fields: dict[int, int] = field(default_factory=dict)


@dataclass
class KernelAuditSpec:
    """Specification for a single Metal kernel variant to compile and audit."""

    key: str
    package: str
    module: str
    label: str
    header: str = ""
    source: str = ""
    input_names: tuple[str, ...] = ()
    output_names: tuple[str, ...] = ()
    raw_msl: str | None = None
    func_name: str | None = None
    t_metal: str = "bfloat16_t"
    template_defs: dict[str, str] = field(default_factory=dict)
    buf_overrides: dict[str, str] = field(default_factory=dict)
    atomic_outputs: bool = False
    math_mode: str = "fast"
    min_gpu_generation: str | None = None
    requires_metal4: bool = False
    check_const_device: bool = True
    hot_path: str = ""
    capture_error: str | None = None


@dataclass
class KernelAuditResult:
    """Compilation, Mach-O Field-14 spill, and ``const device`` audit result."""

    key: str
    package: str
    module: str
    label: str
    status: str  # "ok", "compile_error", "capture_error", "parse_error", "skipped"
    compile_ok: bool
    spill_bytes: int | None
    tg_sram_bytes: int | None
    max_threads: int | None
    thread_execution_width: int | None
    text_bytes: int | None
    const_device_violation: bool
    const_device_error: str | None = None
    compile_error: str | None = None
    skip_reason: str | None = None
    hot_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "key": self.key,
            "package": self.package,
            "module": self.module,
            "label": self.label,
            "status": self.status,
            "compile_ok": self.compile_ok,
            "spill_bytes": self.spill_bytes,
            "tg_sram_bytes": self.tg_sram_bytes,
            "max_threads": self.max_threads,
            "thread_execution_width": self.thread_execution_width,
            "text_bytes": self.text_bytes,
            "const_device_violation": self.const_device_violation,
        }
        if self.const_device_error:
            out["const_device_error"] = self.const_device_error
        if self.compile_error:
            out["compile_error"] = self.compile_error
        if self.skip_reason:
            out["skip_reason"] = self.skip_reason
        if self.hot_path:
            out["hot_path"] = self.hot_path
        return out


@dataclass
class RatchetVerdict:
    """Evaluation result of ``strict`` or ``baseline`` shrink-only ratchet enforcement."""

    passed: bool
    mode: str
    gpu_generation: str
    total_audited: int
    zero_spill_count: int
    spilling_count: int
    skipped_count: int
    compile_error_count: int
    const_device_violation_count: int
    unregistered_modules: list[str]
    failures: list[dict[str, Any]]
    improvements: list[dict[str, Any]]
    legacy_spills: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "mode": self.mode,
            "gpu_generation": self.gpu_generation,
            "total_audited": self.total_audited,
            "zero_spill_count": self.zero_spill_count,
            "spilling_count": self.spilling_count,
            "skipped_count": self.skipped_count,
            "compile_error_count": self.compile_error_count,
            "const_device_violation_count": self.const_device_violation_count,
            "unregistered_modules": list(self.unregistered_modules),
            "failures": list(self.failures),
            "improvements": list(self.improvements),
            "legacy_spills": list(self.legacy_spills),
        }


# ---------------------------------------------------------------------------
# Pure-Python ctypes Metal.framework Compiler Bridge (Zero GPU Dispatch)
# ---------------------------------------------------------------------------

def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in re.findall(r"\d+", ver or ""):
        parts.append(int(tok))
    return tuple(parts)


class _MetalObjCBridge:
    """Thread-safe pure-Python ``ctypes`` bridge to macOS ``Metal.framework``."""

    def __init__(self) -> None:
        self._objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        self._foundation = ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        self._metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")

        self._objc.objc_getClass.argtypes = [ctypes.c_char_p]
        self._objc.objc_getClass.restype = ctypes.c_void_p
        self._objc.sel_registerName.argtypes = [ctypes.c_char_p]
        self._objc.sel_registerName.restype = ctypes.c_void_p
        self._objc.objc_autoreleasePoolPush.argtypes = []
        self._objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
        self._objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
        self._objc.objc_autoreleasePoolPop.restype = None

        self._metal.MTLCreateSystemDefaultDevice.argtypes = []
        self._metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p

        # Pre-bound objc_msgSend typed callables (ARM64 ABI: direct register passing)
        self._msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void_ptr = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void_bool = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void_i64 = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(
            ("objc_msgSend", self._objc)
        )
        self._msg_void_u64 = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)(
            ("objc_msgSend", self._objc)
        )
        self._msg_u64 = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", self._objc)
        )
        self._msg_ptr_cstr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
        )(("objc_msgSend", self._objc))
        self._msg_ptr_ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", self._objc))
        self._msg_bool_i64 = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64
        )(("objc_msgSend", self._objc))
        self._msg_bool_ptr = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", self._objc))
        self._msg_bool_ptr_ptr = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", self._objc))
        self._msg_ptr_ptr_ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", self._objc))
        self._msg_ptr_3ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(("objc_msgSend", self._objc))
        self._msg_pso = ctypes.CFUNCTYPE(
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(("objc_msgSend", self._objc))

        # Cached classes & selectors
        self._cls_nsstring = self._objc.objc_getClass(b"NSString")
        self._cls_nsurl = self._objc.objc_getClass(b"NSURL")
        self._cls_compile_opts = self._objc.objc_getClass(b"MTLCompileOptions")
        self._cls_pso_desc = self._objc.objc_getClass(b"MTLComputePipelineDescriptor")
        self._cls_arch_desc = self._objc.objc_getClass(b"MTLBinaryArchiveDescriptor")
        if not all((
            self._cls_nsstring,
            self._cls_nsurl,
            self._cls_compile_opts,
            self._cls_pso_desc,
            self._cls_arch_desc,
        )):
            raise RuntimeError("Required Objective-C Metal/Foundation classes could not be resolved")

        self._sel_new = self._objc.sel_registerName(b"new")
        self._sel_release = self._objc.sel_registerName(b"release")
        self._sel_name = self._objc.sel_registerName(b"name")
        self._sel_utf8 = self._objc.sel_registerName(b"UTF8String")
        self._sel_str_utf8 = self._objc.sel_registerName(b"stringWithUTF8String:")
        self._sel_file_url = self._objc.sel_registerName(b"fileURLWithPath:")
        self._sel_loc_desc = self._objc.sel_registerName(b"localizedDescription")
        self._sel_responds = self._objc.sel_registerName(b"respondsToSelector:")
        self._sel_supports_family = self._objc.sel_registerName(b"supportsFamily:")
        self._sel_set_math_mode = self._objc.sel_registerName(b"setMathMode:")
        self._sel_set_fast_math = self._objc.sel_registerName(b"setFastMathEnabled:")
        self._sel_set_lang_ver = self._objc.sel_registerName(b"setLanguageVersion:")
        self._sel_new_lib = self._objc.sel_registerName(b"newLibraryWithSource:options:error:")
        self._sel_new_fn = self._objc.sel_registerName(b"newFunctionWithName:")
        self._sel_set_comp_fn = self._objc.sel_registerName(b"setComputeFunction:")
        self._sel_new_pso = self._objc.sel_registerName(
            b"newComputePipelineStateWithDescriptor:options:reflection:error:"
        )
        self._sel_max_threads = self._objc.sel_registerName(b"maxTotalThreadsPerThreadgroup")
        self._sel_exec_width = self._objc.sel_registerName(b"threadExecutionWidth")
        self._sel_tg_mem = self._objc.sel_registerName(b"staticThreadgroupMemoryLength")
        self._sel_new_arch = self._objc.sel_registerName(b"newBinaryArchiveWithDescriptor:error:")
        self._sel_add_fn = self._objc.sel_registerName(
            b"addComputePipelineFunctionsWithDescriptor:error:"
        )
        self._sel_serialize = self._objc.sel_registerName(b"serializeToURL:error:")

        pool = self._objc.objc_autoreleasePoolPush()
        try:
            self._dev = self._metal.MTLCreateSystemDefaultDevice()
        finally:
            self._objc.objc_autoreleasePoolPop(pool)
        if not self._dev:
            raise RuntimeError("MTLCreateSystemDefaultDevice() returned NULL")
        self._cached_host_info: HostMetalInfo | None = None

    def _nsstr(self, s: str) -> int:
        return int(self._msg_ptr_cstr(self._cls_nsstring, self._sel_str_utf8, s.encode("utf-8")) or 0)

    def _py_str(self, ns: int | None) -> str:
        if not ns:
            return ""
        raw = self._msg_cstr(ns, self._sel_utf8)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _err_str(self, err_ptr: ctypes.c_void_p) -> str:
        if not err_ptr.value:
            return ""
        desc = self._msg_ptr(err_ptr.value, self._sel_loc_desc)
        return self._py_str(desc)

    def _make_compile_options(self, math_mode: str = "fast", language_version: int | None = None) -> int:
        opts = int(self._msg_ptr(self._cls_compile_opts, self._sel_new) or 0)
        if not opts:
            raise RuntimeError("MTLCompileOptions new returned NULL")
        try:
            mm_val = _MTL_MATH_MODE.get(math_mode, _MTL_MATH_MODE["fast"])
            if self._msg_bool_ptr(opts, self._sel_responds, self._sel_set_math_mode):
                self._msg_void_i64(opts, self._sel_set_math_mode, mm_val)
            elif self._msg_bool_ptr(opts, self._sel_responds, self._sel_set_fast_math):
                self._msg_void_bool(opts, self._sel_set_fast_math, mm_val != 0)
            if language_version is not None:
                self._msg_void_u64(opts, self._sel_set_lang_ver, int(language_version))
        except Exception:
            self._msg_void(opts, self._sel_release)
            raise
        return opts

    def host_info(self) -> HostMetalInfo:
        if self._cached_host_info is not None:
            return self._cached_host_info
        pool = self._objc.objc_autoreleasePoolPush()
        try:
            name_ns = self._msg_ptr(self._dev, self._sel_name)
            dev_name = self._py_str(name_ns)
            supports_a7 = False
            supports_a8 = False
            supports_a9 = False
            supports_a10 = False
            supports_m4 = False
            if self._msg_bool_ptr(self._dev, self._sel_responds, self._sel_supports_family):
                supports_a7 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_APPLE7))
                supports_a8 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_APPLE8))
                supports_a9 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_APPLE9))
                supports_a10 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_APPLE10))
                supports_m4 = bool(self._msg_bool_i64(self._dev, self._sel_supports_family, _MTL_GPU_FAMILY_METAL4))

            dl = dev_name.lower()
            mac_ver = platform.mac_ver()[0]
            ver_t = _parse_version_tuple(mac_ver)
            # Base M5 can report supportsFamily(Apple10)==False on some macOS builds while
            # advertising "Apple M5" as device name; check both.
            if "m6" in dl:
                gen = "apple11"
            elif supports_a10 or "m5" in dl:
                gen = "apple10"
            elif supports_a9 or "m4" in dl:
                gen = "apple9"
            elif supports_a8 or "m3" in dl:
                gen = "apple8"
            elif supports_a7 or "m2" in dl or "m1" in dl:
                gen = "apple7"
            else:
                gen = "unknown"

            has_nax = (gen in ("apple10", "apple11")) and (not ver_t or ver_t >= (26, 2))
            info = HostMetalInfo(
                available=True,
                device_name=dev_name,
                gpu_generation=gen,
                macos_version=mac_ver,
                supports_metal4=supports_m4,
                supports_apple10_nax=has_nax,
            )
            self._cached_host_info = info
            return info
        finally:
            self._objc.objc_autoreleasePoolPop(pool)

    def check_frontend(
        self,
        msl_source: str,
        *,
        math_mode: str = "fast",
        language_version: int | None = None,
    ) -> tuple[bool, str]:
        """Front-end MSL compilation only (no PSO/archive). Used for constant-buffer guard."""
        pool = self._objc.objc_autoreleasePoolPush()
        opts = 0
        lib = 0
        try:
            opts = self._make_compile_options(math_mode=math_mode, language_version=language_version)
            src_ns = self._nsstr(msl_source)
            if not src_ns:
                return False, "NSString conversion failed for MSL source"
            err = ctypes.c_void_p(0)
            lib = int(
                self._msg_ptr_3ptr(
                    self._dev,
                    self._sel_new_lib,
                    src_ns,
                    opts,
                    ctypes.byref(err),
                )
                or 0
            )
            if not lib:
                return False, self._err_str(err)
            return True, ""
        finally:
            if lib:
                self._msg_void(lib, self._sel_release)
            if opts:
                self._msg_void(opts, self._sel_release)
            self._objc.objc_autoreleasePoolPop(pool)

    def compile_to_archive(
        self,
        msl_source: str,
        func_name: str,
        *,
        math_mode: str = "fast",
        language_version: int | None = None,
    ) -> dict[str, Any]:
        """Compile MSL -> PSO + serialized MTLBinaryArchive bytes on CPU."""
        pool = self._objc.objc_autoreleasePoolPush()
        owned: list[int] = []
        try:
            opts = self._make_compile_options(math_mode=math_mode, language_version=language_version)
            owned.append(opts)

            src_ns = self._nsstr(msl_source)
            if not src_ns:
                return {"ok": False, "error": "NSString conversion failed for MSL source"}

            err = ctypes.c_void_p(0)
            lib = int(
                self._msg_ptr_3ptr(
                    self._dev,
                    self._sel_new_lib,
                    src_ns,
                    opts,
                    ctypes.byref(err),
                )
                or 0
            )
            if not lib:
                return {"ok": False, "error": f"compile error: {self._err_str(err)}"}
            owned.append(lib)

            fn_ns = self._nsstr(func_name)
            if not fn_ns:
                return {"ok": False, "error": f"NSString conversion failed for function name: {func_name}"}
            fn = int(self._msg_ptr_ptr(lib, self._sel_new_fn, fn_ns) or 0)
            if not fn:
                return {"ok": False, "error": f"function not found: {func_name}"}
            owned.append(fn)

            desc = int(self._msg_ptr(self._cls_pso_desc, self._sel_new) or 0)
            if not desc:
                return {"ok": False, "error": "MTLComputePipelineDescriptor new returned NULL"}
            owned.append(desc)
            self._msg_void_ptr(desc, self._sel_set_comp_fn, fn)

            err_pso = ctypes.c_void_p(0)
            pso = int(
                self._msg_pso(
                    self._dev,
                    self._sel_new_pso,
                    desc,
                    0,  # MTLPipelineOptionNone
                    None,
                    ctypes.byref(err_pso),
                )
                or 0
            )
            if not pso:
                return {"ok": False, "error": f"PSO error: {self._err_str(err_pso)}"}
            owned.append(pso)

            max_threads = int(self._msg_u64(pso, self._sel_max_threads))
            exec_width = int(self._msg_u64(pso, self._sel_exec_width))
            tg_mem = int(self._msg_u64(pso, self._sel_tg_mem))

            adesc = int(self._msg_ptr(self._cls_arch_desc, self._sel_new) or 0)
            if not adesc:
                return {"ok": False, "error": "MTLBinaryArchiveDescriptor new returned NULL"}
            owned.append(adesc)

            err_arch = ctypes.c_void_p(0)
            arch = int(
                self._msg_ptr_ptr_ptr(
                    self._dev,
                    self._sel_new_arch,
                    adesc,
                    ctypes.byref(err_arch),
                )
                or 0
            )
            if not arch:
                return {"ok": False, "error": f"binary archive init error: {self._err_str(err_arch)}"}
            owned.append(arch)

            err_arch.value = 0
            added = bool(
                self._msg_bool_ptr_ptr(arch, self._sel_add_fn, desc, ctypes.byref(err_arch))
            )
            if not added:
                return {"ok": False, "error": f"binary archive add error: {self._err_str(err_arch)}"}

            with tempfile.TemporaryDirectory(prefix="fs_spill_guard_") as td:
                out_path = os.path.join(td, "archive.bin")
                out_ns = self._nsstr(out_path)
                url = int(self._msg_ptr_ptr(self._cls_nsurl, self._sel_file_url, out_ns) or 0) if out_ns else 0
                if not url:
                    return {"ok": False, "error": "NSURL fileURLWithPath returned NULL"}
                err_arch.value = 0
                saved = bool(
                    self._msg_bool_ptr_ptr(arch, self._sel_serialize, url, ctypes.byref(err_arch))
                )
                if not saved:
                    return {
                        "ok": False,
                        "error": f"binary archive serialize error: {self._err_str(err_arch)}",
                    }
                arch_bytes = Path(out_path).read_bytes()

            return {
                "ok": True,
                "max_threads": max_threads,
                "thread_execution_width": exec_width,
                "tg_sram_bytes": tg_mem,
                "archive_bytes": arch_bytes,
            }
        finally:
            for obj in reversed(owned):
                if obj:
                    self._msg_void(obj, self._sel_release)
            self._objc.objc_autoreleasePoolPop(pool)


_BRIDGE_LOCK = threading.Lock()
_BRIDGE_SINGLETON: _MetalObjCBridge | None = None
_BRIDGE_INIT_ERROR: str | None = None


def _get_bridge() -> _MetalObjCBridge:
    global _BRIDGE_SINGLETON, _BRIDGE_INIT_ERROR
    if _BRIDGE_SINGLETON is not None:
        return _BRIDGE_SINGLETON
    with _BRIDGE_LOCK:
        if _BRIDGE_SINGLETON is not None:
            return _BRIDGE_SINGLETON
        if _BRIDGE_INIT_ERROR is not None:
            raise RuntimeError(_BRIDGE_INIT_ERROR)
        if platform.system() != "Darwin":
            _BRIDGE_INIT_ERROR = "Metal.framework compiler requires macOS (Darwin)."
            raise RuntimeError(_BRIDGE_INIT_ERROR)
        try:
            _BRIDGE_SINGLETON = _MetalObjCBridge()
            return _BRIDGE_SINGLETON
        except Exception as exc:
            _BRIDGE_INIT_ERROR = f"Failed to initialize Metal.framework bridge: {exc}"
            raise RuntimeError(_BRIDGE_INIT_ERROR) from exc


def is_metal_compiler_available() -> bool:
    """Return True if the host macOS Metal.framework CPU compiler is available."""
    try:
        _get_bridge()
        return True
    except Exception:
        return False


def detect_host_metal_info() -> HostMetalInfo:
    """Query host GPU family, device name, macOS version, and Metal 4/NAX capabilities."""
    if platform.system() != "Darwin":
        return HostMetalInfo(
            available=False,
            device_name="unavailable",
            gpu_generation="unknown",
            macos_version=platform.platform(),
            supports_metal4=False,
            supports_apple10_nax=False,
        )
    try:
        return _get_bridge().host_info()
    except Exception:
        return HostMetalInfo(
            available=False,
            device_name="unavailable",
            gpu_generation="unknown",
            macos_version=platform.mac_ver()[0],
            supports_metal4=False,
            supports_apple10_nax=False,
        )


# ---------------------------------------------------------------------------
# Apple9 / Apple10 AGX Mach-O __GPU_METADATA,__compute Field-14 Parser
# ---------------------------------------------------------------------------

def parse_agx_binary_metadata(arch_bytes: bytes) -> AgxBinaryMetadata:
    """Parse Apple AGX Mach-O ``__GPU_METADATA,__compute`` FlatBuffer Field-14 spill bytes.

    Scans embedded 64-bit Mach-O images (``MH_MAGIC_64 = 0xFEEDFACF``) inside a serialized
    ``MTLBinaryArchive``. When multiple Mach-O slices exist, reports the maximum observed
    stack spill byte count (fail-closed worst case). Returns ``stack_spill_bytes=None`` if
    no valid ``__GPU_METADATA,__compute`` FlatBuffer table is present OR if ANY slice's
    ``__GPU_METADATA,__compute`` section is truncated or fails FlatBuffer bounds validation.
    """
    magic_le = b"\xcf\xfa\xed\xfe"  # MH_MAGIC_64
    n_bytes = len(arch_bytes)
    stack_spill_bytes: int | None = None
    text_bytes: int | None = None
    macho_count = 0
    inner_fields_out: dict[int, int] = {}
    corrupt = False

    def _read_fb_table(
        fb: bytes,
        tbl_pos: int,
        required_u32_fields: tuple[int, ...] = (),
    ) -> tuple[dict[int, tuple[int, int]] | None, int]:
        fb_len = len(fb)
        if tbl_pos < 0 or tbl_pos + 4 > fb_len:
            return None, 0
        vt_rel = struct.unpack_from("<i", fb, tbl_pos)[0]
        vt_pos = tbl_pos - vt_rel
        if vt_pos < 0 or vt_pos + 4 > fb_len:
            return None, 0
        vt_sz, obj_sz = struct.unpack_from("<HH", fb, vt_pos)
        if vt_sz < 4 or (vt_sz % 2) != 0 or vt_pos + vt_sz > fb_len:
            return None, 0
        if obj_sz < 4 or tbl_pos + obj_sz > fb_len:
            return None, 0
        n_f = (vt_sz - 4) // 2
        out_f: dict[int, tuple[int, int]] = {}
        for fi in range(n_f):
            foff = struct.unpack_from("<H", fb, vt_pos + 4 + 2 * fi)[0]
            if foff == 0:
                continue
            if foff < 4 or foff >= obj_sz or tbl_pos + foff >= fb_len:
                return None, 0
            if fi in required_u32_fields and (foff + 4 > obj_sz or tbl_pos + foff + 4 > fb_len):
                return None, 0
            if foff + 4 <= obj_sz and tbl_pos + foff + 4 <= fb_len:
                fpos = tbl_pos + foff
                out_f[fi] = (fpos, int(struct.unpack_from("<I", fb, fpos)[0]))
        return out_f, n_f

    for match in re.finditer(re.escape(magic_le), arch_bytes):
        off = match.start()
        if off + 32 > n_bytes:
            continue
        _magic, _cputype, _cpusubtype, _filetype, ncmds, sizeofcmds, _flags, _ = struct.unpack_from(
            "<IIIIIIII", arch_bytes, off
        )
        cmds_end = off + 32 + sizeofcmds
        if ncmds == 0 or ncmds > 128 or cmds_end > n_bytes:
            continue

        pos = off + 32
        sections: list[tuple[str, str, int, int]] = []
        valid = True
        for _ in range(ncmds):
            if pos + 8 > cmds_end:
                valid = False
                break
            cmd, cmdsize = struct.unpack_from("<II", arch_bytes, pos)
            if cmdsize < 8 or pos + cmdsize > cmds_end:
                valid = False
                break
            if cmd == 0x19:  # LC_SEGMENT_64
                if cmdsize < 72:
                    valid = False
                    break
                nsects = struct.unpack_from("<I", arch_bytes, pos + 64)[0]
                if 72 + nsects * 80 > cmdsize:
                    valid = False
                    break
                spos = pos + 72
                for _ in range(nsects):
                    sectname = arch_bytes[spos : spos + 16].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    segname = arch_bytes[spos + 16 : spos + 32].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    _addr, s_size, s_off = struct.unpack_from("<QQI", arch_bytes, spos + 32)
                    sections.append((segname, sectname, int(s_size), int(s_off)))
                    spos += 80
            pos += cmdsize

        if not valid or not sections:
            continue
        macho_count += 1

        for segname, sectname, s_size, s_off in sections:
            if sectname == "__text":
                text_bytes = max(text_bytes or 0, s_size)
            elif segname == "__GPU_METADATA" and sectname == "__compute":
                fb_start = off + s_off
                fb_end = fb_start + s_size
                if s_size < 16 or s_off < 32 or fb_end > n_bytes:
                    corrupt = True
                    break
                fb = arch_bytes[fb_start:fb_end]
                root = struct.unpack_from("<I", fb, 0)[0]
                root_fields, _ = _read_fb_table(fb, root, required_u32_fields=(0,))
                if root_fields is None or 0 not in root_fields:
                    corrupt = True
                    break
                f0_pos, f0_val = root_fields[0]
                inner_fields, inner_n_f = _read_fb_table(fb, f0_pos + f0_val, required_u32_fields=(14,))
                if inner_fields is None or inner_n_f == 0:
                    corrupt = True
                    break
                # FlatBuffers omits default-zero scalar fields; validated vtable + object bounds guarantee 0 B
                spill = int(inner_fields[14][1]) if 14 in inner_fields else 0
                if stack_spill_bytes is None or spill > stack_spill_bytes:
                    stack_spill_bytes = spill
                    inner_fields_out = {k: v[1] for k, v in inner_fields.items()}
        if corrupt:
            break

    if corrupt:
        return AgxBinaryMetadata(
            stack_spill_bytes=None,
            text_bytes=text_bytes,
            macho_count=macho_count,
            archive_bytes=n_bytes,
            inner_fields={},
        )

    return AgxBinaryMetadata(
        stack_spill_bytes=stack_spill_bytes,
        text_bytes=text_bytes,
        macho_count=macho_count,
        archive_bytes=n_bytes,
        inner_fields=inner_fields_out,
    )


# ---------------------------------------------------------------------------
# Standalone MSL Harness Builder (Dual-Check: device + constant)
# ---------------------------------------------------------------------------

def _apply_address_space(ctype: str, *, is_out: bool, input_address_space: Literal["device", "constant"]) -> str:
    if is_out or input_address_space == "device":
        return ctype
    # Convert read-only input `const device ...` or `device const ...` -> `const constant ...`
    if re.search(r"\b(?:const\s+device|device\s+const)\b", ctype):
        return re.sub(r"\b(?:const\s+device|device\s+const)\b", "const constant", ctype, count=1)
    if re.search(r"\bdevice\b", ctype):
        return re.sub(r"\bdevice\b", "const constant", ctype, count=1)
    return ctype


def _guess_buf_type(
    name: str,
    is_out: bool,
    default_t: str,
    overrides: Mapping[str, str],
    *,
    atomic_outputs: bool = False,
    input_address_space: Literal["device", "constant"] = "device",
) -> str:
    if name in overrides:
        return _apply_address_space(overrides[name], is_out=is_out, input_address_space=input_address_space)

    if is_out:
        qual = "device "
    else:
        qual = "const constant " if input_address_space == "constant" else "const device "

    nl = name.lower()
    base_t = default_t
    if nl in (
        "params", "fused", "cl_fused", "packed", "w", "w_u32", "kw", "vw", "w_q4", "w_q3", "w_packed",
        "codes", "lhs_indices", "rhs_indices", "tile_meta", "tile_count", "tile_offsets",
        "w_gu", "w_down", "w_gate", "w_up", "sign_bits", "pal", "meta", "weights", "w_bytes",
        "k_packed", "v_packed", "k_codes", "v_codes", "b_codes", "q_codes", "e_codes", "hot_indices",
        "out_fused", "tok_ids", "pos_ids", "tiles", "doc_bounds", "n_tok_arr", "ntokarr",
        "hotmeta", "coldmeta", "metacounts", "tokidx", "slotidx", "wgu", "wd",
        "inds", "selector", "complete", "cfg", "src", "dst", "x_meta", "w_meta",
        "signs", "bit_packed", "codes_u32",
    ):
        base_t = "uint"
    elif nl in ("keys_u64", "keys"):
        base_t = "ulong"
    elif nl in (
        "blocks", "slots", "ends", "padding", "pad", "seq_lens", "offsets", "indices", "idx",
        "sink_lens", "hot_starts", "hot_ends", "pos", "positions", "lengths", "parent_idx",
        "slot_ids", "slot_idx", "off_b", "ring_len", "token_map", "block_ids", "cu_seqlens",
        "q_pos", "k_len", "n_blocks", "row_ids", "col_ids", "exp_ids", "expert_ids",
        "complete_per_t", "slice_cfg", "dims", "rstarts", "rends", "rhotlens", "out_idx",
        "valid_lens", "segstarts", "seglens", "owner_idx", "t", "rows_arr", "t_arr", "nblk_arr",
        "pos_arr", "inv_order", "winner", "tile_winners", "allowed", "suflens", "swainitlens",
    ):
        base_t = "int"
    elif nl in (
        "s_state", "state", "state_in", "state_out", "conv_state", "conv_out", "conv_state_in",
        "conv_state_out", "g", "beta", "decay", "scale", "scales_f32", "lse", "m_out", "l_out",
        "o_out", "o_part", "m_part", "l_part", "ml_part", "partial_o", "partial_m", "partial_l",
        "scores", "scores_out", "blk_scores", "out_f32", "y_f32", "h_diag", "alpha_grid", "w_in",
        "r_scales", "state_scales", "ef_buf", "ef_out", "out_u", "out_w", "out_qk_g", "out_head",
        "out_tail", "out_chunk_decay", "in_u", "in_w", "in_qk_g", "in_head", "in_tail",
        "in_chunk_decay", "fparams", "jensen_scale", "mu", "e0", "s_head", "c_pre", "stats",
        "ring_k", "ring_v", "ring_g", "ring_beta", "ring_u", "out_state", "q_f32", "k_f32",
        "v_f32", "s_out", "eps", "eps_arr", "inv_freq", "inv_scale", "scale_arr", "freq", "freqs",
        "mscale", "rweights", "o_sys", "lse_sys", "sinks", "acc_f32", "summary", "tile_scores",
        "om_cvp", "om_ev", "alphas", "logits", "shared_gate", "gates",
    ):
        base_t = "float"
    elif nl in ("r_haar_f16", "r_eff_f16"):
        base_t = "half"
    elif nl in (
        "s_i8", "state_i8", "state_q", "state_q_out", "state_codes_in", "state_codes_out",
        "k_i8", "v_i8", "k_q", "v_q", "q_i8", "x_q", "w_q",
    ):
        base_t = "int8_t"
    elif nl in (
        "s_ef", "ef_u8", "ef_in", "ef_q", "state_ef", "state_ef_out", "state_ef_in",
        "codes_u8", "packed_u8",
    ):
        base_t = "ushort"
    elif nl in ("flags", "w_u8", "sgu", "bgu", "sd", "bd"):
        base_t = "uchar"
    elif nl in ("pal_dev", "pal_h2", "lut_h2"):
        base_t = "half2"
    elif nl in ("k_sink_bf16", "v_sink_bf16", "k_hot_bf16", "v_hot_bf16", "ksink", "vsink", "khot", "vhot"):
        base_t = "bfloat16_t"

    if is_out and atomic_outputs:
        return f"{qual}atomic<{base_t}>*"
    return f"{qual}{base_t}*"


def build_standalone_msl(
    func_name: str,
    header: str,
    source: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
    *,
    t_metal: str = "bfloat16_t",
    template_defs: Mapping[str, str] | None = None,
    buf_overrides: Mapping[str, str] | None = None,
    atomic_outputs: bool = False,
    input_address_space: Literal["device", "constant"] = "device",
) -> str:
    """Wrap an ``mx.fast.metal_kernel`` body into standalone compilable MSL.

    Set ``input_address_space="constant"`` to simulate MLX's ``<= 4 KiB`` constant-buffer
    promotion and catch ``const device T*`` pointer-binding bugs at compile time.
    """
    overrides = buf_overrides or {}
    hdr = header or ""
    if "#include <metal_stdlib>" not in hdr:
        hdr = (
            "#include <metal_stdlib>\n"
            "#include <metal_simdgroup>\n"
            "#include <metal_simdgroup_matrix>\n"
            "using namespace metal;\n"
            + hdr
        )
    if "using bfloat16_t = bfloat;" not in hdr:
        if "using namespace metal;" in hdr:
            hdr = hdr.replace(
                "using namespace metal;",
                "using namespace metal;\nusing bfloat16_t = bfloat;",
                1,
            )
        else:
            hdr += "\nusing namespace metal;\nusing bfloat16_t = bfloat;\n"
    if re.search(r"\blog1p\s*\(", source) and "log1p(" not in hdr:
        hdr += "\ninline float log1p(float x) { return metal::log(1.0f + x); }\n"

    tlines: list[str] = []
    if re.search(r"\bT\b", source) and (not template_defs or "T" not in template_defs) and "T" not in input_names:
        tlines.append(f"using T = {t_metal};")
    for k, v in (template_defs or {}).items():
        if k in _TYPE_TEMPLATE_KEYS:
            tlines.append(f"using {k} = {v};")
        else:
            tlines.append(f"constant constexpr auto {k} = {v};")

    params: list[str] = []
    bidx = 0
    for nm in input_names:
        ct = _guess_buf_type(
            nm,
            False,
            t_metal,
            overrides,
            atomic_outputs=False,
            input_address_space=input_address_space,
        )
        params.append(f"    {ct} {nm} [[buffer({bidx})]]")
        bidx += 1
    for nm in output_names:
        ct = _guess_buf_type(
            nm,
            True,
            t_metal,
            overrides,
            atomic_outputs=atomic_outputs,
            input_address_space="device",
        )
        params.append(f"    {ct} {nm} [[buffer({bidx})]]")
        bidx += 1

    # MLX only synthesizes `*_shape`, `*_strides`, and `*_ndim` metadata parameters for inputs (never outputs).
    for nm in input_names:
        if re.search(rf"\b{re.escape(nm)}_shape\b", source):
            params.append(f"    const constant int* {nm}_shape [[buffer({bidx})]]")
            bidx += 1
        if re.search(rf"\b{re.escape(nm)}_strides\b", source):
            params.append(f"    const constant int64_t* {nm}_strides [[buffer({bidx})]]")
            bidx += 1
        if re.search(rf"\b{re.escape(nm)}_ndim\b", source):
            params.append(f"    const constant int& {nm}_ndim [[buffer({bidx})]]")
            bidx += 1

    for aname, atype, metal_attr in _BUILTIN_ATTRS:
        if re.search(rf"\b{aname}\b", source):
            params.append(f"    {atype} {aname} [[{metal_attr}]]")

    return (
        hdr
        + "\n"
        + "\n".join(tlines)
        + f"\nkernel void {func_name}(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + source
        + "\n}\n"
    )


def _extract_concise_error(err: str, max_lines: int = 3, max_chars: int = 320) -> str:
    lines = [ln.strip() for ln in (err or "").splitlines() if "error:" in ln]
    if not lines:
        lines = [ln.strip() for ln in (err or "").splitlines() if ln.strip()]
    return " | ".join(lines[:max_lines])[:max_chars]


def _gpu_gen_meets(host_gen: str, min_gen: str | None) -> bool:
    if min_gen is None:
        return True
    h_ord = _GPU_GEN_ORDER.get(host_gen, 0)
    m_ord = _GPU_GEN_ORDER.get(min_gen, 999)
    return h_ord >= m_ord


def _needs_metal4_lang_version(msl_source: str) -> bool:
    return (
        "<MetalPerformancePrimitives/" in msl_source
        or "<metal_tensor>" in msl_source
        or "mpp::" in msl_source
    )


def _rewrite_raw_msl_signature_to_constant(msl_source: str, func_name: str | None = None) -> str | None:
    """Rewrite read-only ``const device`` / ``device const`` kernel parameters to ``const constant``.

    Uses balanced-parenthesis scanning (handling ``[[buffer(N)]]`` and comments) so all
    parameters in the kernel signature are rewritten, never truncating at ``buffer(0)``.
    """
    m_hdr = None
    if func_name:
        m_hdr = re.search(
            rf"(?:kernel|\[\[\s*kernel\s*\]\])\s+void\s+{re.escape(func_name)}\s*\(",
            msl_source,
        )
    if m_hdr is None:
        m_hdr = re.search(r"(?:kernel|\[\[\s*kernel\s*\]\])\s+void\s+\w+\s*\(", msl_source)
    if m_hdr is None:
        return None

    sig_start = m_hdr.end()
    depth = 1
    i = sig_start
    n = len(msl_source)
    while i < n and depth > 0:
        ch = msl_source[i]
        if ch == "/" and i + 1 < n and msl_source[i + 1] == "/":
            nl = msl_source.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and msl_source[i + 1] == "*":
            end_blk = msl_source.find("*/", i + 2)
            i = n if end_blk == -1 else end_blk + 2
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if msl_source[i] == "\\":
                    i += 2
                    continue
                if msl_source[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1

    if depth != 0:
        return None
    sig_end = i
    sig_text = msl_source[sig_start:sig_end]
    if not re.search(r"\b(?:const\s+device|device\s+const)\b", sig_text):
        return None
    sig_const = re.sub(r"\b(?:const\s+device|device\s+const)\b", "const constant", sig_text)
    return msl_source[:sig_start] + sig_const + msl_source[sig_end:]


def compile_and_inspect_msl(
    msl_source: str,
    func_name: str,
    *,
    key: str | None = None,
    package: str = "synthetic",
    module: str = "synthetic",
    label: str | None = None,
    math_mode: str = "fast",
    const_msl_source: str | None = None,
    hot_path: str = "",
) -> KernelAuditResult:
    """Compile raw standalone MSL, parse Mach-O Field-14 spill bytes, and optionally run constant-buffer check."""
    bridge = _get_bridge()
    eff_key = key or f"{module}::{func_name}"
    eff_label = label or func_name
    needs_m4 = _needs_metal4_lang_version(msl_source)
    if needs_m4 and not bridge.host_info().supports_metal4:
        return KernelAuditResult(
            key=eff_key,
            package=package,
            module=module,
            label=eff_label,
            status="compile_error",
            compile_ok=False,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            compile_error="Metal 4 language features require a Metal 4 capable host (macOS 26+)",
            hot_path=hot_path,
        )
    lang_ver = _MTL_LANG_VERSION_4_0 if needs_m4 else None

    comp = bridge.compile_to_archive(msl_source, func_name, math_mode=math_mode, language_version=lang_ver)
    if not comp.get("ok"):
        return KernelAuditResult(
            key=eff_key,
            package=package,
            module=module,
            label=eff_label,
            status="compile_error",
            compile_ok=False,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            compile_error=_extract_concise_error(str(comp.get("error", ""))),
            hot_path=hot_path,
        )

    meta = parse_agx_binary_metadata(comp["archive_bytes"])
    if meta.stack_spill_bytes is None:
        return KernelAuditResult(
            key=eff_key,
            package=package,
            module=module,
            label=eff_label,
            status="parse_error",
            compile_ok=True,
            spill_bytes=None,
            tg_sram_bytes=int(comp["tg_sram_bytes"]),
            max_threads=int(comp["max_threads"]),
            thread_execution_width=int(comp["thread_execution_width"]),
            text_bytes=meta.text_bytes,
            const_device_violation=False,
            compile_error="AGX Mach-O __GPU_METADATA,__compute section missing or corrupt in serialized archive",
            hot_path=hot_path,
        )

    const_violation = False
    const_err: str | None = None
    if const_msl_source is not None:
        c_ok, c_raw_err = bridge.check_frontend(
            const_msl_source, math_mode=math_mode, language_version=lang_ver
        )
        # Because `msl_source` already compiled cleanly with `device` inputs, ANY failure
        # when read-only inputs are promoted to `const constant` is a const-device violation.
        if not c_ok:
            const_violation = True
            const_err = _extract_concise_error(c_raw_err, max_lines=2, max_chars=240) or "const constant compile failure"

    return KernelAuditResult(
        key=eff_key,
        package=package,
        module=module,
        label=eff_label,
        status="ok",
        compile_ok=True,
        spill_bytes=int(meta.stack_spill_bytes),
        tg_sram_bytes=int(comp["tg_sram_bytes"]),
        max_threads=int(comp["max_threads"]),
        thread_execution_width=int(comp["thread_execution_width"]),
        text_bytes=meta.text_bytes,
        const_device_violation=const_violation,
        const_device_error=const_err,
        hot_path=hot_path,
    )


def audit_kernel_spec(
    spec: KernelAuditSpec,
    *,
    host_info: HostMetalInfo | None = None,
) -> KernelAuditResult:
    """Compile and dual-check a single ``KernelAuditSpec`` on CPU."""
    if spec.capture_error:
        return KernelAuditResult(
            key=spec.key,
            package=spec.package,
            module=spec.module,
            label=spec.label,
            status="capture_error",
            compile_ok=False,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            compile_error=spec.capture_error,
            hot_path=spec.hot_path,
        )

    info = host_info or detect_host_metal_info()
    if not _gpu_gen_meets(info.gpu_generation, spec.min_gpu_generation):
        return KernelAuditResult(
            key=spec.key,
            package=spec.package,
            module=spec.module,
            label=spec.label,
            status="skipped",
            compile_ok=True,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            skip_reason=f"requires_{spec.min_gpu_generation} (host={info.gpu_generation})",
            hot_path=spec.hot_path,
        )
    if spec.requires_metal4 and not info.supports_metal4:
        return KernelAuditResult(
            key=spec.key,
            package=spec.package,
            module=spec.module,
            label=spec.label,
            status="skipped",
            compile_ok=True,
            spill_bytes=None,
            tg_sram_bytes=None,
            max_threads=None,
            thread_execution_width=None,
            text_bytes=None,
            const_device_violation=False,
            skip_reason="requires_metal4",
            hot_path=spec.hot_path,
        )

    fn = spec.func_name or re.sub(r"[^A-Za-z0-9_]", "_", spec.label)
    if not fn or fn[0].isdigit():
        fn = f"k_{fn}"

    if spec.raw_msl is not None:
        msl_dev = spec.raw_msl
        msl_const = (
            _rewrite_raw_msl_signature_to_constant(msl_dev, func_name=fn)
            if spec.check_const_device
            else None
        )
    else:
        msl_dev = build_standalone_msl(
            fn,
            spec.header,
            spec.source,
            spec.input_names,
            spec.output_names,
            t_metal=spec.t_metal,
            template_defs=spec.template_defs,
            buf_overrides=spec.buf_overrides,
            atomic_outputs=spec.atomic_outputs,
            input_address_space="device",
        )
        msl_const = (
            build_standalone_msl(
                fn,
                spec.header,
                spec.source,
                spec.input_names,
                spec.output_names,
                t_metal=spec.t_metal,
                template_defs=spec.template_defs,
                buf_overrides=spec.buf_overrides,
                atomic_outputs=spec.atomic_outputs,
                input_address_space="constant",
            )
            if (spec.check_const_device and len(spec.input_names) > 0)
            else None
        )

    return compile_and_inspect_msl(
        msl_dev,
        fn,
        key=spec.key,
        package=spec.package,
        module=spec.module,
        label=spec.label,
        math_mode=spec.math_mode,
        const_msl_source=msl_const,
        hot_path=spec.hot_path,
    )


def audit_kernel_specs(
    specs: Sequence[KernelAuditSpec],
    *,
    max_workers: int = 8,
    host_info: HostMetalInfo | None = None,
) -> list[KernelAuditResult]:
    """Audit a batch of ``KernelAuditSpec``s in parallel on CPU threads."""
    info = host_info or detect_host_metal_info()
    # Pre-initialize singleton Metal bridge before fanning out threads
    if any(
        s.capture_error is None
        and _gpu_gen_meets(info.gpu_generation, s.min_gpu_generation)
        and (not s.requires_metal4 or info.supports_metal4)
        for s in specs
    ):
        _get_bridge()

    workers = max(1, int(max_workers))
    if workers == 1 or len(specs) <= 1:
        return [audit_kernel_spec(s, host_info=info) for s in specs]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda s: audit_kernel_spec(s, host_info=info), specs))


# ---------------------------------------------------------------------------
# Static AST Module Coverage Discovery
# ---------------------------------------------------------------------------

def discover_metal_kernel_modules(
    repo_root: Path,
    packages: Sequence[str] | None = None,
) -> dict[str, str]:
    """AST-scan ``packages/*/src/**/*.py`` for modules calling ``*.metal_kernel(...)``.

    Returns mapping ``{importable_module_name: package_dir_name}``.
    """
    pkgs_root = Path(repo_root) / "packages"
    if not pkgs_root.is_dir():
        return {}
    pkg_filter = set(packages) if packages else None
    found: dict[str, str] = {}

    for pkg_dir in sorted(pkgs_root.iterdir()):
        if not pkg_dir.is_dir():
            continue
        pkg_name = pkg_dir.name
        if pkg_filter is not None and pkg_name not in pkg_filter:
            continue
        src_root = pkg_dir / "src"
        if not src_root.is_dir():
            continue
        for py_path in sorted(src_root.rglob("*.py")):
            rel = py_path.relative_to(src_root)
            mod_parts = list(rel.with_suffix("").parts)
            if mod_parts and mod_parts[-1] == "__init__":
                mod_parts = mod_parts[:-1]
            mod_name = ".".join(mod_parts)
            if mod_name == "fast_shared.spill_guard":
                continue
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            has_call = any(
                isinstance(node, ast.Call)
                and (
                    (isinstance(node.func, ast.Attribute) and node.func.attr == "metal_kernel")
                    or (isinstance(node.func, ast.Name) and node.func.id == "metal_kernel")
                )
                for node in ast.walk(tree)
            )
            if has_call:
                found[mod_name] = pkg_name
    return found


def check_registry_coverage(
    repo_root: Path,
    packages: Sequence[str] | None = None,
    registered_modules: Mapping[str, Any] | Sequence[str] | None = None,
) -> list[str]:
    """Return sorted list of ``metal_kernel`` modules missing from the spill-guard registry."""
    discovered = discover_metal_kernel_modules(repo_root, packages=packages)
    reg = set(MODULE_COLLECTORS.keys() if registered_modules is None else registered_modules)
    # These private codec builders are captured by the public vpack collector.
    # List them explicitly so newly added modules still require registration.
    if "fast_shared.vpack_compressed" in reg:
        reg.update(
            f"fast_shared._vpack_{codec}"
            for codec in ("e8", "e8_encode_metal", "grouped9", "gw1b", "l5", "packed10", "pq4d")
        )
    return sorted(m for m in discovered if m not in reg)


# ---------------------------------------------------------------------------
# Lazy-MLX Kernel Capture Harness (Zero GPU Execution)
# ---------------------------------------------------------------------------

class _CaptureStop(Exception):
    """Internal sentinel raised by kernel stubs to halt build+launch wrappers before GPU dispatch."""


class _CapturedKernelStub:
    """Stub returned by monkeypatched ``mx.fast.metal_kernel``; halts any invocation attempt."""

    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise _CaptureStop()


def _has_cache_clear(obj: Any) -> bool:
    """Return True if ``obj`` has a real ``cache_clear`` method without invoking ``__getattr__`` hooks."""
    obj_t = type(obj)
    if issubclass(obj_t, types.ModuleType):
        return False
    try:
        cls_attr = getattr(obj_t, "cache_clear", None)
        if callable(cls_attr):
            return True
        inst_dict = object.__getattribute__(obj, "__dict__")
    except Exception:
        return False
    return isinstance(inst_dict, dict) and callable(inst_dict.get("cache_clear"))


def _contains_stub(obj: Any, _seen: set[int] | None = None, _depth: int = 0) -> bool:
    """Return True if ``obj`` is or transitively contains a ``_CapturedKernelStub``."""
    obj_t = type(obj)
    if obj_t is _CapturedKernelStub:
        return True
    if _depth > 6 or obj is None or obj_t in (str, bytes, int, float, bool, type, types.ModuleType) or issubclass(obj_t, (type, types.ModuleType)):
        return False
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return False
    _seen.add(oid)
    if issubclass(obj_t, dict):
        try:
            items = list(obj.items())
        except Exception:
            return False
        return any(
            _contains_stub(k, _seen, _depth + 1) or _contains_stub(v, _seen, _depth + 1)
            for k, v in items
        )
    if obj_t in (list, tuple, set, frozenset):
        return any(_contains_stub(item, _seen, _depth + 1) for item in obj)
    if _has_cache_clear(obj):
        try:
            wrapped = object.__getattribute__(obj, "__wrapped__")
        except Exception:
            wrapped = None
        for ref in gc.get_referents(obj):
            if ref is wrapped:
                continue
            if _contains_stub(ref, _seen, _depth + 1):
                return True
    if obj_t is types.FunctionType:
        closure = obj.__closure__
        if isinstance(closure, tuple):
            for cell in closure:
                try:
                    if _contains_stub(cell.cell_contents, _seen, _depth + 1):
                        return True
                except ValueError:
                    pass
    return False


def _is_kernel_cache_attr(attr: str, obj: Any) -> bool:
    """Identify module-level kernel cache dicts, singletons, tuples, and ops dicts."""
    if attr.startswith("__"):
        return False
    if (
        _has_cache_clear(obj)
        or inspect.isroutine(obj)
        or inspect.ismodule(obj)
        or type(obj).__name__ == "_gc_func"
        or isinstance(obj, (type, str, bytes, int, float, bool))
    ):
        return False
    upper = attr.upper()
    if isinstance(obj, dict):
        if upper.endswith(("_HEADER_CACHE", "_NP_CACHE", "_LUTS_CACHE", "_TABLES_CACHE", "_CAP_CACHE", "_NAX_CACHE")):
            return False
        if upper.endswith(("_KERNELS", "_KERNEL_CACHE", "_CACHE", "_OPS")) or upper.startswith("_KERN_"):
            if obj and all(isinstance(v, (str, int, float, bool)) for v in obj.values()):
                return False
            return True
        return False
    # Singleton / tuple / Optional kernel cache globals (e.g. _KERN_NOBIAS, _ARGMAX_CONF_KERNEL,
    # _FUSED_PRE_KERN, _METAL_KERNELS, _RESIDUAL_CLAMP_OPS, _E8_ENC_KERNEL, etc.)
    return upper.endswith(("_KERNEL", "_KERN", "_KERNELS", "_KERNEL_CACHE", "_OPS")) or upper.startswith("_KERN_")


def _snapshot_and_clear_module_caches(mod: Any) -> list[tuple[str, str, Any]]:
    """Save module-level kernel caches before capture and clear them so builders rebuild."""
    saved: list[tuple[str, str, Any]] = []
    for attr, obj in list(vars(mod).items()):
        if attr.startswith("__"):
            continue
        if _has_cache_clear(obj):
            try:
                obj.cache_clear()
            except Exception:
                pass
            continue
        if _is_kernel_cache_attr(attr, obj):
            # Optional[dict] singleton caches like `_RESIDUAL_CLAMP_OPS` / `_RMS_NORM_OPS`
            # check `if _X_OPS is not None: return _X_OPS` — reset the module attribute to None
            # rather than mutating the dict in place so callers keep their dict reference and
            # the builder cleanly rebuilds under the capture monkeypatch.
            if isinstance(obj, dict) and not attr.upper().endswith("_OPS"):
                saved.append(("dict", attr, dict(obj)))
                obj.clear()
            else:
                saved.append(("attr", attr, obj))
                setattr(mod, attr, None)
    return saved


def _scrub_module_stubs(mod: Any) -> None:
    """Remove any ``_CapturedKernelStub`` references left in module globals or caches."""
    for attr, obj in list(vars(mod).items()):
        if attr.startswith("__"):
            continue
        if _has_cache_clear(obj):
            try:
                obj.cache_clear()
            except Exception:
                pass
            continue
        if isinstance(obj, _CapturedKernelStub):
            setattr(mod, attr, None)
        elif isinstance(obj, dict):
            bad_keys = [k for k, v in obj.items() if _contains_stub(k) or _contains_stub(v)]
            for k in bad_keys:
                obj.pop(k, None)
        elif isinstance(obj, list):
            if any(_contains_stub(item) for item in obj):
                obj[:] = [item for item in obj if not _contains_stub(item)]
        elif isinstance(obj, set):
            bad_items = [item for item in obj if _contains_stub(item)]
            for item in bad_items:
                obj.discard(item)
        elif isinstance(obj, tuple) and _contains_stub(obj):
            setattr(mod, attr, None)
        elif _contains_stub(obj):
            setattr(mod, attr, None)


def _restore_and_scrub_module(mod: Any, saved: Sequence[tuple[str, str, Any]]) -> None:
    """Restore snapshotted pre-capture caches and scrub any leaked ``_CapturedKernelStub`` refs."""
    for kind, attr, orig_val in saved:
        if kind == "dict":
            cur = getattr(mod, attr, None)
            if isinstance(cur, dict):
                cur.clear()
                cur.update(orig_val)
            else:
                setattr(mod, attr, dict(orig_val))
        else:
            setattr(mod, attr, orig_val)
    _scrub_module_stubs(mod)


def find_captured_stub_leaks(modules: Mapping[str, Any] | None = None) -> list[str]:
    """Scan loaded modules and report any attribute still holding a ``_CapturedKernelStub``."""
    mods = sys.modules if modules is None else modules
    leaks: list[str] = []
    for mod_name, mod in list(mods.items()):
        if mod is None or mod_name == __name__:
            continue
        try:
            mod_vars = vars(mod)
        except TypeError:
            continue
        for attr, obj in list(mod_vars.items()):
            if attr.startswith("__"):
                continue
            if _contains_stub(obj):
                leaks.append(f"{mod_name}.{attr}")
    return sorted(leaks)


def _scrub_sys_modules_stubs() -> None:
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name == __name__:
            continue
        try:
            mod_vars = vars(mod)
        except TypeError:
            continue
        for attr, obj in list(mod_vars.items()):
            if attr.startswith("__"):
                continue
            if _contains_stub(obj):
                _scrub_module_stubs(mod)
                break


def _extract_math_mode(compile_options: Any) -> str:
    if isinstance(compile_options, Mapping):
        mm = str(compile_options.get("math_mode", "fast")).lower()
        if mm in _MTL_MATH_MODE:
            return mm
    return "fast"


def _capture_kernels(
    fn_call: Callable[[], Any],
    *,
    stop_after: int | None = None,
) -> list[dict[str, Any]]:
    """Invoke ``fn_call`` with ``mx.fast.metal_kernel`` monkeypatched to capture MSL specs."""
    import mlx.core as mx  # noqa: PLC0415  (lazy import only inside kernel discovery)

    captured: list[dict[str, Any]] = []
    orig = mx.fast.metal_kernel

    def _cap(
        name: str,
        input_names: Sequence[str],
        output_names: Sequence[str],
        source: str,
        header: str = "",
        ensure_row_contiguous: bool = True,
        atomic_outputs: bool = False,
        compile_options: Any = None,
    ) -> Any:
        del ensure_row_contiguous
        rec = {
            "name": str(name),
            "header": str(header or ""),
            "source": str(source or ""),
            "input_names": tuple(str(x) for x in input_names),
            "output_names": tuple(str(x) for x in output_names),
            "atomic_outputs": bool(atomic_outputs),
            "math_mode": _extract_math_mode(compile_options),
        }
        captured.append(rec)
        if stop_after is not None and len(captured) >= stop_after:
            raise _CaptureStop()
        return _CapturedKernelStub(rec)

    mx.fast.metal_kernel = _cap  # type: ignore[assignment]
    try:
        try:
            fn_call()
        except _CaptureStop:
            pass
    finally:
        mx.fast.metal_kernel = orig
    return captured


def _capture_module_import_kernels(module_name: str, file_path: Path) -> list[dict[str, Any]]:
    """Execute a module in an isolated temporary module namespace to capture top-level kernels."""
    def _load() -> None:
        if "." in module_name:
            pkg, leaf = module_name.rsplit(".", 1)
            tmp_name = f"{pkg}._spill_guard_iso_{leaf}"
        else:
            tmp_name = f"_spill_guard_iso_{module_name}"
        spec = importlib.util.spec_from_file_location(tmp_name, str(file_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load module spec for {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[tmp_name] = mod
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop(tmp_name, None)

    return _capture_kernels(_load)


def _ensure_repo_src_on_path(repo_root: Path) -> None:
    pkgs_root = Path(repo_root) / "packages"
    if not pkgs_root.is_dir():
        return
    for pkg_dir in sorted(pkgs_root.iterdir()):
        src_dir = pkg_dir / "src"
        if src_dir.is_dir():
            s = str(src_dir)
            if s not in sys.path:
                sys.path.insert(0, s)


class BaselineLoosenError(ValueError):
    """Raised when ``--update-baseline`` would loosen an existing architecture's spill or const-device ratchet."""

    def __init__(self, violations: Sequence[Mapping[str, Any]], *, gpu_generation: str) -> None:
        self.violations: list[dict[str, Any]] = [dict(v) for v in violations]
        self.gpu_generation: str = str(gpu_generation)
        lines = [
            f"Refusing to loosen existing '{self.gpu_generation}' baseline for {len(self.violations)} kernel(s) "
            "(shrink-only ratchet; pass --allow-loosen --loosen-reason '<justification>' only when fixing the root cause is impossible):"
        ]
        for v in self.violations:
            kind = v.get("kind", "loosen")
            key = v.get("key", "<unknown>")
            if kind in ("spill_loosen", "new_spilling_kernel"):
                lines.append(
                    f"  - [{kind}] {key}: {v['old_spill_bytes']} B -> {v['new_spill_bytes']} B (+{v['delta_bytes']} B)"
                )
            elif kind in ("const_device_loosen", "new_const_device_violation"):
                lines.append(
                    f"  - [{kind}] {key}: const_device_violation False -> True ({v.get('error', '')})"
                )
            else:
                lines.append(f"  - [{kind}] {key}: {v.get('error', v.get('detail', ''))}")
        super().__init__("\n".join(lines))


class _CollectorCtx:
    """Helper context passed to each registered module collector."""

    def __init__(self, repo_root: Path, package: str, module: str) -> None:
        self.repo_root = Path(repo_root)
        self.package = package
        self.module = module
        self.specs: list[KernelAuditSpec] = []
        self._seen_keys: set[str] = set()

    def _append_spec(self, spec: KernelAuditSpec) -> None:
        if spec.key in self._seen_keys:
            raise ValueError(f"Duplicate kernel audit key emitted by collector: {spec.key}")
        self._seen_keys.add(spec.key)
        self.specs.append(spec)

    def add_captured(
        self,
        label: str,
        rec: Mapping[str, Any],
        *,
        hot_path: str = "",
        t_metal: str = "bfloat16_t",
        template_defs: Mapping[str, str] | None = None,
        buf_overrides: Mapping[str, str] | None = None,
        min_gpu_generation: str | None = None,
        requires_metal4: bool = False,
        check_const_device: bool = True,
    ) -> None:
        key = f"{self.module}::{label}"
        self._append_spec(
            KernelAuditSpec(
                key=key,
                package=self.package,
                module=self.module,
                label=label,
                header=str(rec.get("header", "")),
                source=str(rec.get("source", "")),
                input_names=tuple(rec.get("input_names", ())),
                output_names=tuple(rec.get("output_names", ())),
                t_metal=t_metal,
                template_defs=dict(template_defs or {}),
                buf_overrides=dict(buf_overrides or {}),
                atomic_outputs=bool(rec.get("atomic_outputs", False)),
                math_mode=str(rec.get("math_mode", "fast")),
                min_gpu_generation=min_gpu_generation,
                requires_metal4=requires_metal4,
                check_const_device=check_const_device,
                hot_path=hot_path,
            )
        )

    def capture_one(
        self,
        label: str,
        mod: Any,
        fn_call: Callable[[], Any],
        *,
        hot_path: str = "",
        t_metal: str = "bfloat16_t",
        template_defs: Mapping[str, str] | None = None,
        buf_overrides: Mapping[str, str] | None = None,
        min_gpu_generation: str | None = None,
        requires_metal4: bool = False,
        check_const_device: bool = True,
        stop_after: int | None = None,
        pick_index: int = -1,
        expected_name: str | None = None,
    ) -> None:
        saved = _snapshot_and_clear_module_caches(mod)
        try:
            recs = _capture_kernels(fn_call, stop_after=stop_after)
            if not recs:
                raise RuntimeError("Builder returned without invoking mx.fast.metal_kernel")
            if expected_name is not None:
                matched = [r for r in recs if str(r.get("name", "")) == expected_name]
                if not matched:
                    got_names = [str(r.get("name", "")) for r in recs]
                    raise RuntimeError(
                        f"Expected metal_kernel name {expected_name!r}, captured {got_names!r}"
                    )
                chosen = matched[pick_index]
            else:
                chosen = recs[pick_index]
            self.add_captured(
                label,
                chosen,
                hot_path=hot_path,
                t_metal=t_metal,
                template_defs=template_defs,
                buf_overrides=buf_overrides,
                min_gpu_generation=min_gpu_generation,
                requires_metal4=requires_metal4,
                check_const_device=check_const_device,
            )
        except Exception as exc:
            self._append_spec(
                KernelAuditSpec(
                    key=f"{self.module}::{label}",
                    package=self.package,
                    module=self.module,
                    label=label,
                    hot_path=hot_path,
                    capture_error=f"capture error: {exc}",
                )
            )
        finally:
            _restore_and_scrub_module(mod, saved)

    def capture_many(
        self,
        mod: Any,
        fn_call: Callable[[], Any],
        *,
        prefix: str = "",
        hot_path: str = "",
        t_metal: str = "bfloat16_t",
        template_defs: Mapping[str, str] | None = None,
        buf_overrides: Mapping[str, str] | None = None,
        min_gpu_generation: str | None = None,
        requires_metal4: bool = False,
        check_const_device: bool = True,
        stop_after: int | None = None,
        per_name_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        saved = _snapshot_and_clear_module_caches(mod)
        try:
            recs = _capture_kernels(fn_call, stop_after=stop_after)
            if not recs:
                raise RuntimeError("Builder returned without invoking mx.fast.metal_kernel")
            seen: dict[str, int] = {}
            for rec in recs:
                raw_name = str(rec["name"])
                cnt = seen.get(raw_name, 0)
                seen[raw_name] = cnt + 1
                lbl = f"{prefix}{raw_name}" if cnt == 0 else f"{prefix}{raw_name}_{cnt}"
                extra = dict((per_name_overrides or {}).get(raw_name, {}))
                eff_ov = dict(buf_overrides or {})
                eff_ov.update(extra.get("buf_overrides", {}))
                eff_td = dict(template_defs or {})
                eff_td.update(extra.get("template_defs", {}))
                self.add_captured(
                    lbl,
                    rec,
                    hot_path=str(extra.get("hot_path", hot_path)),
                    t_metal=str(extra.get("t_metal", t_metal)),
                    template_defs=eff_td,
                    buf_overrides=eff_ov,
                    min_gpu_generation=extra.get("min_gpu_generation", min_gpu_generation),
                    requires_metal4=bool(extra.get("requires_metal4", requires_metal4)),
                    check_const_device=bool(extra.get("check_const_device", check_const_device)),
                )
        except Exception as exc:
            self._append_spec(
                KernelAuditSpec(
                    key=f"{self.module}::{prefix}capture",
                    package=self.package,
                    module=self.module,
                    label=f"{prefix}capture",
                    hot_path=hot_path,
                    capture_error=f"capture error: {exc}",
                )
            )
        finally:
            _restore_and_scrub_module(mod, saved)


# ---------------------------------------------------------------------------
# Registered Module Collectors (ALL 35 Metal Kernel Modules on main)
# ---------------------------------------------------------------------------

def _collect_fast_shared_l5_metal(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import l5_metal as lm

    for block_size in (64, 4096):
        ctx.capture_one(
            f"rht{block_size}_bf16",
            lm,
            lambda bs=block_size: lm._get_rht_kernel(bs, mx.bfloat16, mx.bfloat16, False),
            hot_path="L5 FWHT activation transform",
            t_metal="bfloat16_t",
            buf_overrides={
                "x_in": "const device bfloat16_t*",
                "sign_bits": "const device uint*",
                "params": "const device uint*",
                "x_out": "device bfloat16_t*",
            },
        )
    for bt in (2, 4):
        for r, rn in ((3, 2), (4, 2), (5, 1)):
            for dg in ((False, True) if r >= 4 else (False,)):
                for dt, tname in (("bf16", "bfloat16_t"), ("fp16", "half")):
                    ctx.capture_one(
                        f"l5_sparse_grp_bt{bt}_r{r}_dg{int(dg)}_{dt}",
                        lm,
                        lambda bt=bt, r=r, rn=rn, dg=dg: lm._get_l5_sparse_grouped_kernel(
                            bt, r, 8, rn, True, True, True, dg
                        ),
                        hot_path="L5 MoE sparse grouped",
                        t_metal=tname,
                    )
    for bt in (2, 4):
        for r in (4, 5):
            ctx.capture_one(
                f"l5_sparse_grp_lut_bt{bt}_r{r}_dg1_bf16",
                lm,
                lambda bt=bt, r=r: lm._get_l5_sparse_grouped_lut_kernel(bt, r, True, True, True),
                hot_path="L5 MoE sparse grouped integer-LUT (fs-82ev)",
                t_metal="bfloat16_t",
            )
    for r, kl, rn, dt, tname in (
        (3, 8, 2, "bf16", "bfloat16_t"),
        (4, 8, 2, "fp16", "half"),
        (5, 8, 1, "fp16", "half"),
        (4, 8, 2, "bf16", "bfloat16_t"),
        (5, 8, 1, "bf16", "bfloat16_t"),
    ):
        ctx.capture_one(
            f"l5_bsep_r{r}_kl{kl}_rn{rn}_{dt}",
            lm,
            lambda r=r, kl=kl, rn=rn: lm._get_l5_b_sep_kernel(
                box_bits=r, k_lanes=kl, rn=rn, tg_simds=4, symmetric=True, use_subgain=True, dual_grid=(r >= 4)
            ),
            hot_path="L5 M=1 B_sep decode",
            t_metal=tname,
        )
    for r in (4, 5):
        ctx.capture_one(
            f"l5_bsep_lut_r{r}_dg1_bf16",
            lm,
            lambda r=r: lm._get_l5_b_sep_lut_kernel(
                box_bits=r, symmetric=True, use_subgain=True, dual_grid=True
            ),
            hot_path="L5 M=1 R4/R5 BF16 LUT decode (fs-twyp)",
            t_metal="bfloat16_t",
        )
    for bm in (2, 3, 4):
        for r in (4, 5):
            ctx.capture_one(
                f"l5_mt_lut_bm{bm}_r{r}_bf16",
                lm,
                lambda bm=bm, r=r: lm._get_l5_b_sep_mt_lut_kernel(
                    bm=bm, box_bits=r, symmetric=True, use_subgain=True, dual_grid=True
                ),
                hot_path="L5 M=2..4 R4/R5 BF16 MT-LUT (fs-3gia)",
                t_metal="bfloat16_t",
            )
    for mk in ("dense", "grouped"):
        for bm in (16, 32):
            for r in (4, 5):
                ctx.capture_one(
                    f"l5_mma_{mk}_bm{bm}_r{r}_dg1_bf16",
                    lm,
                    lambda mk=mk, bm=bm, r=r: lm._get_l5_mma_kernel(
                        mk, bm, 64, r, True, True, mx.bfloat16, mk == "grouped", True
                    ),
                    hot_path="L5 Prefill / B>=5 MMA",
                    t_metal="bfloat16_t",
                )
    for em in ("fast", "accurate"):
        for r in (4, 5):
            ctx.capture_one(
                f"l5_enc_{em}_r{r}_dg1",
                lm,
                lambda em=em, r=r: lm._get_l5_fused_enc_kernel(
                    encoder_mode=em, box_bits=r, apply_fwht64=True, use_subgain=True, dual_grid=True
                ),
                hot_path="L5 GPU weight packager",
                t_metal="float",
                buf_overrides={
                    "w": "const device float*",
                    "alpha_grid": "const device float*",
                    "out_fused": "device uint*",
                    "fused": "device uint*",
                },
            )
    # Apple10 NAX kernels (skipped cleanly on Apple9 hosts)
    ctx.capture_one(
        "l5_nax_mpp_dense_bm64_r4_bf16",
        lm,
        lambda: lm._get_l5_nax_mpp_kernel(
            bm=64, bn=64, num_sgs=4, box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, dual_grid=True
        ),
        hot_path="L5 Apple10 NAX MPP dense",
        t_metal="bfloat16_t",
        min_gpu_generation="apple10",
        requires_metal4=True,
    )
    ctx.capture_one(
        "l5_naxtile_dense_bm64_r4_bf16",
        lm,
        lambda: lm._get_l5_naxtile_kernel(
            mode_kind="dense", bm=64, bn=64, wm=2, wn=2, sk=16, box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, dual_grid=True
        ),
        hot_path="L5 Apple10 NAXTile dense",
        t_metal="bfloat16_t",
        min_gpu_generation="apple10",
        requires_metal4=True,
    )


def _collect_fast_shared_l5_d8(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import l5_d8 as d8

    for bpw in (3, 4):
        ctx.capture_one(
            f"l5_d8_{bpw}bpw_lut_qmv_bf16",
            d8,
            lambda bpw=bpw: d8._get_l5_d8_lut_qmv_kernel(bpw, multi_row=False),
            hot_path="L5-D8 M=1 LUT QMV (fs-9jse)",
            t_metal="bfloat16_t",
        )
        ctx.capture_one(
            f"l5_d8_{bpw}bpw_exact_f32_qmv",
            d8,
            lambda bpw=bpw: d8._get_l5_d8_f32_qmv_kernel(bpw),
            hot_path="L5-D8 exact FP32 QMV",
            t_metal="float",
        )
        for bm in (16, 32):
            ctx.capture_one(
                f"l5_d8_{bpw}bpw_mma_bm{bm}_bf16",
                d8,
                lambda bpw=bpw, bm=bm: d8._get_l5_d8_mma_kernel(bpw, bm, mx.bfloat16),
                hot_path="L5-D8 M>=2 tiled MMA",
                t_metal="bfloat16_t",
            )


def _collect_fast_shared_e8_lattice(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import e8_lattice as e8

    e8_ov = {
        "codes": "const device uint*",
        "scales": "const device half*",
        "cl_fused": "const device uint*",
    }
    ctx.capture_one(
        "e8_fwht64_bf16",
        e8,
        lambda: e8._get_fwht64_kernel(mx.bfloat16, mx.bfloat16),
        hot_path="E8 FWHT-64 transform",
        t_metal="bfloat16_t",
        buf_overrides={"x": "const device bfloat16_t*", "signs": "const device int8_t*", "out": "device bfloat16_t*"},
    )
    ctx.capture_one(
        "e8_enc_3b_g64",
        e8,
        lambda: e8._get_e8_enc_kernel(),
        hot_path="E8 GPU 3-bit quantizer",
        t_metal="float",
        buf_overrides={"w": "const device float*", "codes": "device uint*", "scales": "device half*"},
    )
    ctx.capture_one(
        "e8_tile_builder_cap256",
        e8,
        lambda: e8._get_tile_builder_kernel(256),
        hot_path="E8 MoE sorted tile builder",
        t_metal="uint",
    )
    ctx.capture_one(
        "e8_swiglu_fwht64_bf16",
        e8,
        lambda: e8._get_swiglu_fwht64_kernel(mx.bfloat16, mx.bfloat16, False),
        hot_path="E8 fused SwiGLU + FWHT-64",
        t_metal="bfloat16_t",
        buf_overrides={"gate": "const device bfloat16_t*", "up": "const device bfloat16_t*", "signs": "const device int8_t*", "out": "device bfloat16_t*"},
    )
    for bits in (2, 3):
        for kl in (8, 16):
            for cm in (("none", "wc1_c") if bits == 2 else ("none",)):
                ctx.capture_one(
                    f"e8_{bits}b_dec_kl{kl}_{cm}_bf16",
                    e8,
                    lambda bits=bits, kl=kl, cm=cm: e8._get_e8_decode_kernel(bits, kl, True, cm),
                    hot_path="E8 M=1 QMV decode",
                    t_metal="bfloat16_t",
                    buf_overrides=e8_ov,
                )
    for kl in (8, 16):
        for cm in ("none", "wc1_c"):
            ctx.capture_one(
                f"e8_2b_cl1152_kl{kl}_{cm}_bf16",
                e8,
                lambda kl=kl, cm=cm: e8._get_e8_2b_cl1152_kernel(kl, True, cm),
                hot_path="E8-2b cl1152 decode",
                t_metal="bfloat16_t",
                buf_overrides=e8_ov,
            )
    for bt in (2, 4):
        for bits, cl in ((3, False), (2, False), (2, True)):
            ctx.capture_one(
                f"e8_sparse_grp_bt{bt}_{bits}b_cl{int(cl)}_bf16",
                e8,
                lambda bt=bt, bits=bits, cl=cl: e8._get_sparse_grouped_kernel(
                    bt, bits, 8, True, True, cl1152=cl, compand_mode="wc1_c" if (bits == 2 and cl) else "none"
                ),
                hot_path="E8 MoE sparse grouped (fs-n7gy)",
                t_metal="bfloat16_t",
                buf_overrides=e8_ov,
            )
    for bm in (16, 32):
        for bits, cl in ((3, False), (2, True)):
            ctx.capture_one(
                f"e8_mma_grp_bm{bm}_{bits}b_cl{int(cl)}_bf16",
                e8,
                lambda bm=bm, bits=bits, cl=cl: e8._get_mma_grouped_kernel(
                    bm, 64, bits, True, mx.bfloat16, True, cl1152=cl
                ),
                hot_path="E8 MoE MMA prefill",
                t_metal="bfloat16_t",
                buf_overrides=e8_ov,
            )
    # Apple10 NAX kernels
    ctx.capture_one(
        "e8_nax_mpp_bm64_3b_bf16",
        e8,
        lambda: e8._get_e8_nax_mpp_kernel(bm=64, bn=64, num_sgs=4, bits=3, symmetric=True, dtype=mx.bfloat16),
        hot_path="E8 Apple10 NAX MPP",
        t_metal="bfloat16_t",
        buf_overrides=e8_ov,
        min_gpu_generation="apple10",
        requires_metal4=True,
    )
    ctx.capture_one(
        "e8_naxtile_bm64_3b_bf16",
        e8,
        lambda: e8._get_e8_naxtile_kernel(mode_kind="dense", bm=64, bn=64, wm=2, wn=2, sk=16, bits=3, symmetric=True, dtype=mx.bfloat16),
        hot_path="E8 Apple10 NAXTile",
        t_metal="bfloat16_t",
        buf_overrides=e8_ov,
        min_gpu_generation="apple10",
        requires_metal4=True,
    )


def _collect_fast_shared_kv_decode_metal(ctx: _CollectorCtx) -> None:
    from fast_shared import _kv_decode_metal as kvd

    kv_ov = {
        "Q": "const device bfloat16_t*",
        "Kw": "const device uint*",
        "Vw": "const device uint*",
        "Ks": "const device bfloat16_t*",
        "Kb": "const device bfloat16_t*",
        "Vs": "const device bfloat16_t*",
        "Vb": "const device bfloat16_t*",
        "params": "const device int*",
        "fparams": "const device float*",
        "Ksink": "const device bfloat16_t*",
        "Vsink": "const device bfloat16_t*",
        "Khot": "const device bfloat16_t*",
        "Vhot": "const device bfloat16_t*",
        "RStarts": "const device int*",
        "REnds": "const device int*",
        "RHotLens": "const device int*",
        "o_out": "device float*",
        "m_out": "device float*",
        "l_out": "device float*",
        "out": "device bfloat16_t*",
        "lse_out": "device float*",
    }
    has_resolver = hasattr(kvd, "_resolve_sg_and_block")
    for kb, vb, gt, sh in (
        (4, 4, 4, False),
        (4, 4, 4, True),
        (8, 8, 4, True),
        (4, 3, 4, True),
        (4, 4, 2, True),
        (8, 8, 2, True),
    ):
        if has_resolver:
            sg_q, sg_t, bt = kvd._resolve_sg_and_block(head_dim=256, gqa_tile=gt, s_len=1, num_sg=None, block_t=None)
        else:
            sg_q, sg_t, bt = (1, 4, 32) if gt >= 3 else (1, 8, 16)
        ctx.capture_one(
            f"kv_dec_d256_k{kb}v{vb}_gt{gt}_sh{int(sh)}",
            kvd,
            lambda kb=kb, vb=vb, gt=gt, sg_q=sg_q, sg_t=sg_t, bt=bt, sh=sh: kvd._build_flash_decode_d256_kernel(
                kb, vb, gt, sg_q, sg_t, bt, sh, False, False, False
            ),
            hot_path="Dense FlashDecoding D=256",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=kv_ov,
        )
    for kb, vb, gt, sh in ((4, 4, 4, True), (8, 8, 4, True), (4, 3, 4, True), (4, 4, 2, True)):
        if has_resolver:
            sg_q, sg_t, _bt = kvd._resolve_sg_and_block(head_dim=128, gqa_tile=gt, s_len=1, num_sg=None, block_t=None)
            fn_d128 = lambda kb=kb, vb=vb, gt=gt, sg_q=sg_q, sg_t=sg_t, sh=sh: kvd._build_flash_decode_d128_2tok_kernel(
                kb, vb, gt, sg_q, sg_t, sh, False, False, False
            )
        else:
            sg_q, sg_t = (1, 4) if gt >= 3 else (1, 8)
            fn_d128 = lambda kb=kb, vb=vb, gt=gt, sg_q=sg_q, sg_t=sg_t, sh=sh: kvd._build_flash_decode_d128_2tok_kernel(
                kb, vb, gt, sg_q, sg_t, sh, False, False, False
            )
        ctx.capture_one(
            f"kv_dec_d128_k{kb}v{vb}_gt{gt}_sh{int(sh)}",
            kvd,
            fn_d128,
            hot_path="Dense FlashDecoding D=128",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=kv_ov,
        )
    for d in (128, 256):
        for sp in (8, 32):
            ctx.capture_one(
                f"kv_dec_reduce_d{d}_sp{sp}",
                kvd,
                lambda d=d, sp=sp: kvd._build_splitk_reduce_exp2_kernel(d, sp, False),
                hot_path="FlashDecoding Stage-2 Split-K reduce",
                t_metal="bfloat16_t",
                template_defs={"T": "bfloat16_t"},
                buf_overrides=kv_ov,
            )


def _collect_fast_shared_gdn_kernels(ctx: _CollectorCtx) -> None:
    from fast_shared import gdn_kernels as gdn

    gdn_tdefs = {
        "InT": "bfloat16_t",
        "StT": "float",
        "Hv": "32",
        "Hk": "16",
        "Dk": "128",
        "Dv": "128",
        "TILE_ROWS": "4",
        "TG_DV": "16",
    }
    gdn_ov = {
        "q": "const device bfloat16_t*",
        "k": "const device bfloat16_t*",
        "v": "const device bfloat16_t*",
        "g": "const device float*",
        "beta": "const device float*",
        "state_in": "const device float*",
        "state_out": "device float*",
        "state_codes_in": "const device int8_t*",
        "state_codes_out": "device int8_t*",
        "state_scales_in": "const device bfloat16_t*",
        "state_scales_out": "device bfloat16_t*",
        "state_ef_in": "const device ushort*",
        "state_ef_out": "device ushort*",
        "state_pool": "const device float*",
        "state_codes_pool": "const device int8_t*",
        "state_scales_pool": "const device bfloat16_t*",
        "state_ef_pool": "const device ushort*",
        "y": "device bfloat16_t*",
        "out_y": "device bfloat16_t*",
        "dims": "const device int*",
        "flags": "const device uchar*",
        "slot_ids": "const device int*",
        "slot_idx": "const device int*",
        "t_arr": "const device int*",
        "v_lens": "const device int*",
        "mask": "const device uchar*",
        "x": "const device bfloat16_t*",
        "conv_w": "const device bfloat16_t*",
        "a_in": "const device bfloat16_t*",
        "b_in": "const device bfloat16_t*",
        "a_log": "const device float*",
        "dt_bias": "const device float*",
        "q_out": "device bfloat16_t*",
        "k_out": "device bfloat16_t*",
        "v_out": "device bfloat16_t*",
        "g_out": "device float*",
        "beta_out": "device bfloat16_t*",
        "parent_idx": "const device int*",
        "tree_depth": "const device int*",
        "state_slots": "device float*",
        "conv_slots": "device bfloat16_t*",
        "out_Ab": "device float*",
        "out_QK_g": "device float*",
        "out_head": "device float*",
        "out_tail": "device float*",
        "out_chunk_decay": "device float*",
        "in_Ab": "const device float*",
        "in_QK_g": "const device float*",
        "in_head": "const device float*",
        "in_tail": "const device float*",
        "in_chunk_decay": "const device float*",
        "ring_k": "const device bfloat16_t*",
        "ring_v": "const device bfloat16_t*",
        "ring_g": "const device float*",
        "ring_beta": "const device float*",
    }
    for st in ("dense", "i8", "i8_ef4"):
        for eo in ((False, True) if st == "dense" else (False,)):
            ctx.capture_one(
                f"gdn_dec_shared_{st}_eo{int(eo)}",
                gdn,
                lambda st=st, eo=eo: gdn._make_gdn_decode_shared_kernel(
                    segmented=False, state=st, exact_order=eo
                ),
                hot_path="GDN B=1/batched decode",
                t_metal="bfloat16_t",
                template_defs=gdn_tdefs,
                buf_overrides=gdn_ov,
            )
    for st in ("dense", "i8_ef4"):
        ctx.capture_one(
            f"gdn_slot_{st}",
            gdn,
            lambda st=st: gdn._get_gdn_slot_kernel(state=st, masked=False, exact_order=False),
            hot_path="GDN rolling slot decode",
            t_metal="bfloat16_t",
            template_defs=gdn_tdefs,
            buf_overrides=gdn_ov,
        )
    ctx.capture_one(
        "gdn_fused_pre",
        gdn,
        lambda: gdn._get_fused_gdn_pre_kernel(),
        hot_path="GDN fused conv+qknorm+gates",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "HEAD_DIM": "128", "BF16_EXACT": "true"},
        buf_overrides=gdn_ov,
    )
    ctx.capture_one(
        "gdn_tree_wy_verify_dense",
        gdn,
        lambda: gdn._get_gdn_tree_wy_verify_kernel(state="dense", has_state=True, has_ring=False),
        hot_path="GDN speculative tree WY verify",
        t_metal="bfloat16_t",
        template_defs={**gdn_tdefs, "MAX_N": "16"},
        buf_overrides={
            **gdn_ov,
            "parent_ids": "const device int*",
            "N_arr": "const device int*",
            "v_tilde": "device float*",
        },
    )
    ctx.capture_one(
        "gdn_replay_flush_i8_ef4",
        gdn,
        lambda: gdn._get_gdn_replay_flush_kernel(state="i8_ef4", has_state=True),
        hot_path="GDN ReplaySSM flush",
        t_metal="bfloat16_t",
        template_defs={**gdn_tdefs, "TILE_R": "16"},
        buf_overrides={
            **gdn_ov,
            "k_ring": "const device bfloat16_t*",
            "v_tilde_ring": "const device float*",
            "log_g_ring": "const device float*",
            "l_arr": "const device int*",
        },
    )
    ctx.capture_one(
        "gdn_chunk_wy_prep_c32",
        gdn,
        lambda: gdn._get_gdn_chunk_wy_prep_kernel(),
        hot_path="GDN Chunkwise WY prefill prep (fs-3b5m)",
        t_metal="bfloat16_t",
        template_defs={"InT": "bfloat16_t", "Hv": "32", "Hk": "16", "Dk": "128"},
        buf_overrides=gdn_ov,
    )
    for has_state in (False, True):
        for dk in (64, 128):
            ctx.capture_one(
                f"gdn_chunk_wy_scan_d{dk}_s{int(has_state)}",
                gdn,
                lambda has_state=has_state, dk=dk: gdn._get_gdn_chunk_wy_scan_kernel(
                    has_state=has_state, dk=dk
                ),
                hot_path="GDN Chunkwise WY prefill scan (fs-3b5m)",
                t_metal="bfloat16_t",
                template_defs={"InT": "bfloat16_t", "StT": "float", "Hv": "32", "Hk": "16", "Dk": str(dk), "Dv": "128"},
                buf_overrides=gdn_ov,
            )


def _collect_fast_shared_kv_sketch(ctx: _CollectorCtx) -> None:
    from fast_shared import kv_sketch as ks

    ks_ov = {
        "Q": "const device bfloat16_t*",
        "K": "const device bfloat16_t*",
        "V": "const device bfloat16_t*",
        "Kw": "const device uint*",
        "Vw": "const device uint*",
        "Ks": "const device bfloat16_t*",
        "Kb": "const device bfloat16_t*",
        "Vs": "const device bfloat16_t*",
        "Vb": "const device bfloat16_t*",
        "K_i8": "const device int8_t*",
        "V_i8": "const device int8_t*",
        "K_s": "const device half*",
        "V_s": "const device half*",
        "K_pre": "const device bfloat16_t*",
        "V_pre": "const device bfloat16_t*",
        "Ks_doc": "const device bfloat16_t*",
        "Vs_doc": "const device bfloat16_t*",
        "V_sys": "const device bfloat16_t*",
        "V_doc": "const device bfloat16_t*",
        "V_doc_i8": "const device int8_t*",
        "V_doc_s": "const device half*",
        "W_kn": "const device bfloat16_t*",
        "inv_freq": "const device float*",
        "blocks": "const device int*",
        "slots": "const device int*",
        "ends": "const device int*",
        "padding": "const device int*",
        "params": "const device int*",
        "fparams": "const device float*",
        "scale": "const device float*",
        "o_part": "device float*",
        "m_part": "device float*",
        "l_part": "device float*",
        "o_out": "device float*",
        "m_out": "device float*",
        "l_out": "device float*",
        "out": "device bfloat16_t*",
        "lse": "device float*",
        "codes": "device uint*",
        "codes_in": "const device uint*",
        "keys_u64": "const device ulong*",
        "keys_u32": "const device uint*",
        "scores": "device float*",
        "pre_scores": "const device half*",
        "q_prep": "device float*",
        "q_in": "const device float*",
        "q_planes": "const device ulong*",
        "q_meta": "const device float*",
        "q_ab": "const device float*",
        "kv_ord16": "device ushort*",
        "hist": "device uint*",
        "bnd": "device int*",
        "out_idx": "device int*",
        "complete": "const device int*",
        "survivors": "const device int*",
        "slot_ids": "const device uint*",
        "positions": "const device uint*",
        "start_idxs": "const device uint*",
        "pos_offsets": "const device uint*",
        "valid_lens": "const device uint*",
        "pre_valid_lens": "const device uint*",
        "slot_lengths": "const device uint*",
        "cfg": "const device uint*",
        "slice_cfg": "const device uint*",
        "c_pre": "const device float*",
        "mus": "const device float*",
        "e0s": "const device float*",
        "s_heads": "const device float*",
        "r_base_pad_f16": "const device half*",
        "r_eff_f16": "const device half*",
        "out_u64": "device ulong*",
        "out_u32": "device uint*",
    }
    ctx.capture_one(
        "splitk_reduce_d256_sp8",
        ks,
        lambda: ks._build_splitk_reduce_kernel(256, 8),
        hot_path="SketchKVCache Split-K reduce",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_th_d256_gqa8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_kernel(256, 8, "th", 4),
        hot_path="SketchKVCache sparse gather 4D",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_ht_q4_gqa8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_quant_ht_kernel(8, 4, 4),
        hot_path="SketchKVCache sparse gather Q4",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_th_qsa_blk_gqa8",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_th_qsa_blocks_kernel(8, 4, 8),
        hot_path="SketchKVCache QSA blocks",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_th_qsa_batched_q4",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_th_qsa_blocks_batched_kernel(8, 4, 8, 4, False),
        hot_path="SketchKVCache QSA batched Q4",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "splitk_reduce_qsa_win_gqa8",
        ks,
        lambda: ks._build_splitk_reduce_qsa_bf16_win_kernel(8, 4, 8, False),
        hot_path="SketchKVCache QSA window reduce",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "defl240_hist11_stage1_gqa8",
        ks,
        lambda: ks._build_defl240_hist11_stage1_kernel(8, ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache defl240 Stage-1",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "hist11_compact_split",
        ks,
        lambda: ks._build_hist11_compact_split_kernel(),
        hot_path="SketchKVCache Hist11 compact split",
        t_metal="uint",
        buf_overrides={
            "kv_ord16": "const device ushort*",
            "hist": "const device uint*",
            "cfg": "const device uint*",
            "split_strict": "device int*",
            "split_bnd_idx": "device int*",
            "split_bnd_ord": "device ushort*",
            "split_cnt": "device uint*",
            "bnd_meta": "device uint*",
        },
    )
    ctx.capture_one(
        "hist11_bnd_finalize",
        ks,
        lambda: ks._build_hist11_bnd_finalize_kernel(),
        hot_path="SketchKVCache Hist11 boundary finalize",
        t_metal="uint",
        buf_overrides={
            "split_strict": "const device int*",
            "split_bnd_idx": "const device int*",
            "split_bnd_ord": "const device ushort*",
            "split_cnt": "const device uint*",
            "bnd_meta": "const device uint*",
            "survivors_out": "device int*",
        },
    )
    ctx.capture_one(
        "defl496_notrig_hist11_stage1_gqa4",
        ks,
        lambda: ks._build_defl496_notrig_hist11_stage1_kernel(4, 4, 2),
        hot_path="SketchKVCache defl496 Stage-1",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={**ks_ov, "q_planes": "const device uint*"},
    )
    # B=1 unbatched + B>1 batched SketchKVCache / SketchKVCacheD512 kernels (fs-qmbh)
    ctx.capture_one(
        "encode_keys_defl240",
        ks,
        lambda: ks._build_encode_keys_defl240_gpu_kernel(ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache B=1 defl240 GPU encoder",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "encode_keys_defl240_batched",
        ks,
        lambda: ks._build_encode_keys_defl240_batched_gpu_kernel(ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache B>1 defl240 GPU encoder",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "encode_keys_defl128_batched",
        ks,
        lambda: ks._build_encode_keys_defl128_batched_gpu_kernel(ks.ROPE_LLAMA31_D128),
        hot_path="SketchKVCache B>1 defl128 GPU encoder",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "encode_keys_defl496_batched",
        ks,
        lambda: ks._build_encode_keys_defl496_batched_gpu_kernel(),
        hot_path="SketchKVCacheD512 B>1 defl496 GPU encoder",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "q_prep_defl240_batched",
        ks,
        lambda: ks._build_q_prep_defl240_batched_kernel(8, ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache B>1 defl240 query prep",
        t_metal="bfloat16_t",
        buf_overrides={**ks_ov, "q_planes": "device ulong*", "q_meta": "device float*", "q_ab": "device float*"},
    )
    ctx.capture_one(
        "q_prep_defl128_batched",
        ks,
        lambda: ks._build_q_prep_defl128_batched_kernel(4),
        hot_path="SketchKVCache B>1 defl128 query prep",
        t_metal="bfloat16_t",
        buf_overrides={**ks_ov, "q_planes": "device ulong*", "q_meta": "device float*", "q_ab": "device float*"},
    )
    ctx.capture_one(
        "q_prep_defl496_batched",
        ks,
        lambda: ks._build_q_prep_defl496_batched_kernel(4, 4, False),
        hot_path="SketchKVCacheD512 B>1 defl496 query prep",
        t_metal="bfloat16_t",
        buf_overrides={**ks_ov, "q_planes": "device uint*", "q_meta": "device float*"},
    )
    ctx.capture_one(
        "defl240_hist11_stage1_batched",
        ks,
        lambda: ks._build_defl240_hist11_stage1_batched_kernel(8, ks.ROPE_QWEN35_D256),
        hot_path="SketchKVCache B>1 defl240 Stage-1",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "defl128_hist11_stage1_batched",
        ks,
        lambda: ks._build_defl128_hist11_stage1_batched_kernel(4, ks.ROPE_LLAMA31_D128),
        hot_path="SketchKVCache B>1 defl128 Stage-1",
        t_metal="bfloat16_t",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "defl496_notrig_hist11_stage1_batched",
        ks,
        lambda: ks._build_defl496_notrig_hist11_stage1_batched_kernel(4, 4, 2),
        hot_path="SketchKVCacheD512 B>1 defl496 Stage-1",
        t_metal="bfloat16_t",
        buf_overrides={**ks_ov, "q_planes": "const device uint*"},
    )
    ctx.capture_one(
        "fp16_prefix_ord16_hist",
        ks,
        lambda: ks._build_fp16_prefix_ord16_hist_kernel(8),
        hot_path="SketchKVCache B>1 shared-prefix hist",
        t_metal="half",
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "hist11_compact_split_batched_single",
        ks,
        lambda: ks._build_hist11_compact_split_batched_kernel(two_zone=False),
        hot_path="SketchKVCache B>1 Hist11 compact single",
        t_metal="uint",
        buf_overrides={
            "kv_ord16": "const device ushort*",
            "hist": "const device uint*",
            "slot_lengths": "const device uint*",
            "cfg": "const device uint*",
            "split_strict": "device int*",
            "split_bnd_idx": "device int*",
            "split_bnd_ord": "device ushort*",
            "split_cnt": "device uint*",
            "bnd_meta": "device uint*",
        },
    )
    ctx.capture_one(
        "hist11_compact_split_batched_twozone",
        ks,
        lambda: ks._build_hist11_compact_split_batched_kernel(two_zone=True),
        hot_path="SketchKVCache B>1 Hist11 compact two-zone",
        t_metal="uint",
        buf_overrides={
            "ord16_pre": "const device ushort*",
            "hist_pre": "const device uint*",
            "ord16_suf": "const device ushort*",
            "hist_suf": "const device uint*",
            "slot_lengths": "const device uint*",
            "cfg": "const device uint*",
            "split_strict": "device int*",
            "split_bnd_idx": "device int*",
            "split_bnd_ord": "device ushort*",
            "split_cnt": "device uint*",
            "bnd_meta": "device uint*",
        },
    )
    ctx.capture_one(
        "sparse_gather_4d_th_batched",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_batched_kernel(256, 8, "th", 4),
        hot_path="SketchKVCache B>1 sparse gather 4D",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_quant_ht_batched",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_quant_ht_batched_kernel(256, 8, 4, 0.0625, 4, False),
        hot_path="SketchKVCache B>1 sparse gather Q4",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )
    ctx.capture_one(
        "sparse_gather_4d_d512_kvi8_th_batched",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_d512_kvi8_th_batched_kernel(4, 0.044194, 4, 4, False),
        hot_path="SketchKVCacheD512 B>1 kv_i8 gather",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={**ks_ov, "K": "const device int8_t*", "V": "const device int8_t*"},
    )
    ctx.capture_one(
        "sparse_gather_4d_d512_v_only_batched",
        ks,
        lambda: ks._build_sparse_gather_sdpa_4d_d512_v_only_batched_kernel(4, 0.044194, 128, False, 4, 4, False),
        hot_path="SketchKVCacheD512 B>1 V-only gather",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=ks_ov,
    )


def _collect_fast_shared_topk_metal(ctx: _CollectorCtx) -> None:
    from fast_shared import topk_metal as tm

    for stable in (False, True):
        ctx.capture_one(
            "hist11_fp16bin_topk_f32_1tg" + ("_stable" if stable else ""),
            tm,
            lambda stable=stable: tm._build_hist11_fp16bin_topk_f32_kernel(stable_ties=stable),
            hot_path="Hist11Exact Top-K",
            t_metal="float",
            buf_overrides={
                "scores": "const device float*",
                "complete": "const device int*",
                "cfg": "const device int*",
                "blocks": "device int*",
            },
        )


def _collect_fast_shared_subspace_adapter(ctx: _CollectorCtx) -> None:
    from fast_shared import subspace_adapter as sa

    ctx.capture_many(
        sa,
        lambda: sa._get_residual_norm_clamp_ops(),
        hot_path="Subspace residual norm clamp fwd/bwd",
        t_metal="bfloat16_t",
        template_defs={"T_D": "bfloat16_t", "T_Y": "bfloat16_t"},
        buf_overrides={
            "delta": "const device bfloat16_t*",
            "y_base": "const device bfloat16_t*",
            "grad_out": "const device bfloat16_t*",
            "params": "const device uint*",
            "fparams": "const device float*",
            "out": "device bfloat16_t*",
            "grad_delta": "device bfloat16_t*",
        },
    )
    if hasattr(sa, "_get_rms_normalize_ops"):
        ctx.capture_many(
            sa,
            lambda: sa._get_rms_normalize_ops(),
            hot_path="Subspace fused RMS-norm fwd/bwd (fs-0z0j)",
            t_metal="bfloat16_t",
            template_defs={"T_X": "bfloat16_t", "T_G": "bfloat16_t"},
            buf_overrides={
                "x": "const device bfloat16_t*",
                "grad_out": "const device bfloat16_t*",
                "params": "const device uint*",
                "fparams": "const device float*",
                "out": "device bfloat16_t*",
                "grad_x": "device bfloat16_t*",
            },
        )


def _collect_fast_shared_moe_router_metal(ctx: _CollectorCtx) -> None:
    from fast_shared import moe_router_metal as mr

    for with_bias in (False, True):
        ctx.capture_one(
            f"moe_router_fp32_bias{int(with_bias)}",
            mr,
            lambda wb=with_bias: mr._get_kernel(wb),
            hot_path="FP32 MoE router GEMV",
            t_metal="bfloat16_t",
            template_defs={"IT": "bfloat16_t", "WT": "bfloat16_t"},
            buf_overrides={
                "x": "const device bfloat16_t*",
                "gate_w": "const device bfloat16_t*",
                "bias": "const device float*",
                "logits": "device float*",
            },
        )


def _collect_fast_shared_moe_xort_mixed_metal(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import moe_xort_mixed_metal as omx

    base_ov = {
        "x": "const device bfloat16_t*",
        "packed": "const device uint*",
        "meta": "const device uint*",
        "pal_dev": "const device half*",
        "w_hot": "const device uint*",
        "bias": "const device half*",
        "lhs_indices": "const device uint*",
        "rhs_indices": "const device uint*",
        "params": "const device uint*",
        "out": "device bfloat16_t*",
    }
    ctx.capture_one(
        "omx_xort_prefill_4x4", omx, lambda: omx._get_four_token_prefill_kernel(mx),
        hot_path="GPT-OSS 20B M4 Pro dense expert prefill", min_gpu_generation="apple9",
        t_metal="half",
        buf_overrides={"x": "const device half*", "weights": "const device half*",
                       "lhs": "const device uint*", "groups": "const device uint*",
                       "params": "const device uint*", "out": "device half*"},
    )
    ctx.capture_one(
        "omx_xort_decode_routes", omx, lambda: omx._get_decode_routes_kernel(mx),
        hot_path="GPT-OSS 20B grouped decode", min_gpu_generation="apple10",
        buf_overrides={"rhs_indices": "const device uint*", "params": "const device uint*",
                       "routes": "device uint*"},
    )
    for has_bias, fused in ((False, False), (True, False), (True, True)):
        ctx.capture_one(
            f"omx_xort_grouped_decode_bias{int(has_bias)}_act{int(fused)}", omx,
            lambda has_bias=has_bias, fused=fused: omx._get_grouped_decode_qmv_kernel(mx, has_bias, fused),
            hot_path="GPT-OSS 20B grouped decode", min_gpu_generation="apple10",
            t_metal="half", template_defs={"T": "half"},
            buf_overrides={**base_ov, "x": "const device half*", "out": "device half*",
                           "routes": "const device uint*", "bias": "const device bfloat16_t*"},
        )
    for depth in (12, 14):
        for hf in ("none", "mxfp4", "affine_q4_g64"):
            ov = dict(base_ov)
            tdefs = {"T": "bfloat16_t", "ScalarT": "half"}
            if hf == "mxfp4":
                ov["s_hot"] = "const device uchar*"
            elif hf == "affine_q4_g64":
                ov["s_hot"] = "const device bfloat16_t*"
                ov["b_hot"] = "const device bfloat16_t*"
                tdefs["ScaleT"] = "bfloat16_t"
            for km in (False, True):
                ctx.capture_one(
                    f"omx_xort_qmv_L{depth}_{hf}_m{int(km)}_bf16",
                    omx,
                    lambda depth=depth, hf=hf, km=km: omx._get_omx_xort_qmv_kernel(
                        mx,
                        L=depth,
                        hot_format=hf,
                        k_lanes=8,
                        rn=2,
                        tg_simds=2,
                        k_mod64=km,
                        has_bias=True,
                        dtype_tag="bf16_f16",
                    ),
                    hot_path="oMX-XORT Mixed Hot+XORT MoE QMV",
                    t_metal="bfloat16_t",
                    template_defs=tdefs,
                    buf_overrides=ov,
                )
            for act in ("clamped_swiglu", "swiglu", "geglu"):
                ctx.capture_one(
                    f"omx_xort_fgu_L{depth}_{hf}_{act}_split_bf16",
                    omx,
                    lambda depth=depth, hf=hf, act=act: omx._get_omx_xort_fused_gu_act_kernel(
                        mx,
                        L=depth,
                        hot_format=hf,
                        act=act,
                        gu_layout="split",
                        k_lanes=8,
                        tg_simds=2,
                        k_mod64=True,
                        has_bias=True,
                        dtype_tag="bf16_f16",
                    ),
                    hot_path="oMX-XORT Mixed Hot+XORT Fused Gate-Up-Act",
                    t_metal="bfloat16_t",
                    template_defs=tdefs,
                    buf_overrides=ov,
                )


def _collect_fast_shared_moe_qmv_metal(ctx: _CollectorCtx) -> None:
    from fast_shared import moe_qmv_metal as mq

    mq_ov = {
        "x": "const device bfloat16_t*",
        "w_q4": "const device uint*",
        "s_q4": "const device bfloat16_t*",
        "b_q4": "const device bfloat16_t*",
        "w_q3": "const device uint*",
        "s_q3": "const device bfloat16_t*",
        "b_q3": "const device bfloat16_t*",
        "expert_ids": "const device uint*",
        "out": "device bfloat16_t*",
    }
    for bits in (3, 4):
        ctx.capture_one(
            f"moe_qmv_unif_{bits}b_2048x1024",
            mq,
            lambda bits=bits: mq._build_uniform_qmv_kernel(2048, 1024, bits),
            hot_path="MoE Q3/Q4 uniform QMV",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=mq_ov,
        )
        ctx.capture_one(
            f"moe_qmv_unif_gu_{bits}b_2048x512",
            mq,
            lambda bits=bits: mq._build_uniform_gate_up_act_kernel(2048, 512, bits),
            hot_path="MoE fused gate+up+SiLU",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=mq_ov,
        )
    ctx.capture_one(
        "moe_qmv_mixed_2048x1024",
        mq,
        lambda: mq._build_mixed_qmv_kernel(2048, 1024),
        hot_path="MoE mixed Q4|Q3 QMV",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=mq_ov,
    )
    ctx.capture_one(
        "moe_qmv_mixed_gu_2048x512",
        mq,
        lambda: mq._build_mixed_gate_up_act_kernel(2048, 512),
        hot_path="MoE mixed Q4|Q3 fused gate+up+SiLU",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=mq_ov,
    )


def _collect_fast_shared_exact_linear_kernels(ctx: _CollectorCtx) -> None:
    from fast_shared import exact_linear_kernels as elk

    ov = {
        "x": "const device bfloat16_t*",
        "w": "const device uint*",
        "scales": "const device bfloat16_t*",
        "biases": "const device bfloat16_t*",
        "out": "device bfloat16_t*",
    }
    for bits, nr in ((4, 1), (4, 4), (4, 8), (8, 4), (8, 8)):
        ctx.capture_one(
            f"exact_qmv_b{bits}_r{nr}",
            elk,
            lambda bits=bits, nr=nr: elk._get_multi_row_qmv_kernel(nr, 2048, 2048, 64, bits, "qmv_fast"),
            hot_path="Exact B=1..8 Q4/Q8 QMV",
            t_metal="bfloat16_t",
            buf_overrides=ov,
        )
    for bits, nr in ((2, 8), (4, 8)):
        ctx.capture_one(
            f"exact_qmv_fast_stream_b{bits}_r{nr}",
            elk,
            lambda bits=bits, nr=nr: elk._get_multi_row_qmv_kernel(nr, 2048, 2048, 64, bits, "fast_stream"),
            hot_path="Exact B=8 Q2/Q4 production fast_stream QMV",
            t_metal="bfloat16_t",
            buf_overrides=ov,
        )
    for bits, nr in ((3, 4), (6, 4)):
        ctx.capture_one(
            f"exact_qmv356_b{bits}_r{nr}",
            elk,
            lambda bits=bits, nr=nr: elk._get_multi_row_qmv_356_kernel(nr, 64, bits, 8),
            hot_path="Exact 3/6-bit QMV",
            t_metal="bfloat16_t",
            buf_overrides=ov,
        )


def _collect_fast_shared_argmax(ctx: _CollectorCtx) -> None:
    from fast_shared import argmax as am

    ctx.capture_one(
        "argmax_conf_stats_1pass",
        am,
        lambda: am._get_argmax_conf_kernel(),
        hot_path="1-pass argmax + confidence stats",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "V": "262144"},
        buf_overrides={"x": "const device bfloat16_t*", "out_idx": "device int*", "stats": "device float*"},
    )
    ctx.capture_one(
        "argmax_nan",
        am,
        lambda: am._get_argmax_nan_kernel(),
        hot_path="NaN-safe argmax",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "V": "262144"},
        buf_overrides={"x": "const device bfloat16_t*", "out_idx": "device int*"},
    )


def _collect_fast_shared_kv_quant(ctx: _CollectorCtx) -> None:
    from fast_shared import kv_quant as kvq

    ctx.capture_many(
        kvq,
        lambda: kvq._get_metal_fwht64_kernels(),
        hot_path="KV QuaRot FWHT-64 SIMD",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            "inp": "const device bfloat16_t*",
            "signs": "const device int8_t*",
            "params": "const device uint*",
            "out": "device bfloat16_t*",
        },
    )


def _collect_fast_shared_metal_mpp(ctx: _CollectorCtx) -> None:
    from fast_shared import metal_mpp as mpp

    for ep in ("none", "bias", "bias_gelu"):
        ctx.capture_one(
            f"mpp_matmul_64x64_{ep}",
            mpp,
            lambda ep=ep: mpp.make_mpp_matmul_kernel(f"fs_mpp_mm_{ep}", epilogue=ep, tm=64, tn=64, sgs=4),
            hot_path="Metal 4 MPP FP16 matmul",
            t_metal="half",
            buf_overrides={
                "A": "const device half*",
                "B": "const device half*",
                "Bias": "const device half*",
                "C": "device half*",
            },
            requires_metal4=True,
        )


def _collect_fast_shared_metal_mpp_bf16(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import metal_mpp_bf16 as mppb

    ctx.capture_one(
        "mpp_bf16_linear_32x32",
        mppb,
        lambda: mppb.make_mpp_bf16_linear_kernel(32, 32),
        hot_path="Metal 4 MPP BF16 linear",
        t_metal="bfloat",
        buf_overrides={"A": "const device bfloat*", "B": "const device bfloat*", "C": "device bfloat*"},
        requires_metal4=True,
    )
    ctx.capture_one(
        "mpp_bf16_geglu_64x32",
        mppb,
        lambda: mppb.make_mpp_bf16_geglu_kernel(64, 32),
        hot_path="Metal 4 MPP BF16 fused GeGLU",
        t_metal="bfloat",
        buf_overrides={
            "A": "const device bfloat*",
            "Wg": "const device bfloat*",
            "Wu": "const device bfloat*",
            "Out": "device bfloat*",
        },
        requires_metal4=True,
    )
    # Build-and-launch fused_geglu_split captured via _CaptureStop on kernel call (zero GPU dispatch!)
    dummy = mx.zeros((1, 16), dtype=mx.bfloat16, stream=mx.cpu)
    ctx.capture_one(
        "fused_geglu_split_bf16",
        mppb,
        lambda: mppb.fused_geglu_split(dummy),
        hot_path="Fused GeGLU split",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={"gate_up": "const device bfloat16_t*", "out": "device bfloat16_t*"},
        stop_after=1,
    )


def _collect_fast_shared_metal_mpp_int8(ctx: _CollectorCtx) -> None:
    from fast_shared import metal_mpp_int8 as mppi

    ctx.capture_one(
        "mpp_qx_i8_k64_bf16_2048",
        mppi,
        lambda: mppi._get_qx_kernel(2048, "bf16"),
        hot_path="W8A8 activation INT8 quantizer",
        t_metal="bfloat16_t",
        buf_overrides={"x": "const device bfloat16_t*", "x_q": "device int8_t*", "x_meta": "device uint*"},
    )
    ctx.capture_one(
        "mpp_int8_gemm_w8_inline_bf16",
        mppi,
        lambda: mppi._get_gemm_kernel(
            bits=8, k=2048, n=4096, tm=64, tn=64, sgs=4, has_bias=False, out_dtype_name="bf16", inline_weight_unpack=True
        ),
        hot_path="Apple10 NAX W8A8 inline unpack GEMM",
        t_metal="bfloat",
        buf_overrides={
            "x_q": "const device int8_t*",
            "x_meta": "const device uint*",
            "wq": "const device uint*",
            "w_scales": "const device bfloat*",
            "w_biases": "const device bfloat*",
            "out": "device bfloat*",
        },
        min_gpu_generation="apple10",
        requires_metal4=True,
    )


def _collect_fast_shared_qsa_indexer_32b(ctx: _CollectorCtx) -> None:
    from fast_shared import qsa_indexer_32b as qi

    qi_ov = {
        "Q": "const device bfloat16_t*",
        "K": "const device bfloat16_t*",
        "mu": "const device float*",
        "e0": "const device float*",
        "s_head": "const device float*",
        "r_haar_f16": "const device half*",
        "r_eff_f16": "const device half*",
        "c_pre": "const device float*",
        "jensen_scale": "const device float*",
        "keys_u64": "const device ulong*",
        "complete_per_t": "const device int*",
        "slice_cfg": "const device int*",
        "blk_scores": "device float*",
        "out_keys": "device ulong*",
        "q_prep": "device float*",
        "q_in": "const device float*",
    }
    for kt in (2, 4):
        ctx.capture_one(
            f"qsa_idx_rb2_112_kt{kt}",
            qi,
            lambda kt=kt: qi._build_single_launch_indexer_rb2_112_kernel(k_tile=kt, jensen_mode="linear"),
            hot_path="QSA 32B indexer score",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=qi_ov,
        )
    ctx.capture_one(
        "qsa_idx_composed_kt4",
        qi,
        lambda: qi._build_single_launch_indexer_composed_kernel(k_tile=4),
        hot_path="QSA composed 32B indexer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=qi_ov,
    )
    ctx.capture_one(
        "qsa_encode_blocks_rb2_112",
        qi,
        lambda: qi._build_encode_blocks_rb2_112_kernel(),
        hot_path="QSA 32B block encoder",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=qi_ov,
    )
    ctx.capture_one(
        "qsa_idx_rb2_112_q_prep",
        qi,
        lambda: qi._build_rb2_112_q_prep_kernel(),
        hot_path="QSA 32B query prep",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **qi_ov,
            "mu_slots": "const device float*",
            "slot_ids": "const device int*",
            "q_planes": "device ulong*",
            "q_meta": "device float*",
        },
    )
    ctx.capture_one(
        "qsa_idx_rb2_112_score_qt4",
        qi,
        lambda: qi._build_rb2_112_score_qt4_kernel(k_tile=4),
        hot_path="QSA 32B qt4 scorer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=qi_ov,
    )


def _collect_fast_shared_roofline(ctx: _CollectorCtx) -> None:
    from fast_shared import roofline as rf

    ctx.capture_one(
        "probe_mpp_64x64_fp16",
        rf,
        lambda: rf._build_mpp_64x64("float16"),
        hot_path="Roofline MPP 64x64 probe",
        t_metal="half",
        buf_overrides={"A": "const device half*", "B": "const device half*", "Dims": "const device uint*", "C": "device half*"},
        requires_metal4=True,
    )
    ctx.capture_one(
        "probe_mpp_64x64_bf16",
        rf,
        lambda: rf._build_mpp_64x64("bfloat16"),
        hot_path="Roofline MPP 64x64 BF16 probe",
        t_metal="bfloat",
        buf_overrides={"A": "const device bfloat*", "B": "const device bfloat*", "Dims": "const device uint*", "C": "device bfloat*"},
        requires_metal4=True,
    )


def _collect_fast_shared_vpack_compressed(ctx: _CollectorCtx) -> None:
    from fast_shared import vpack_compressed as vp

    vp_ov = {
        "q": "const device float*",
        "q_f16": "const device half*",
        "q_packed": "const device uint*",
        "q_scales": "const device float*",
        "q_center": "const device float*",
        "signs": "const device int8_t*",
        "codes": "const device uint*",
        "codes_u8": "const device uchar*",
        "scales": "const device half*",
        "biases": "const device half*",
        "meta": "const device uint*",
        "lut": "const device float*",
        "lut_f16": "const device half*",
        "cb": "const device float*",
        "x": "const device float*",
        "w": "const device float*",
        "scores": "device float*",
        "out": "device float*",
        "out_codes": "device uint*",
        "out_meta": "device uint*",
        "params": "const device uint*",
        "fparams": "const device float*",
        "docs": "const device half*",
        "doc_offsets": "const device int*",
        "cand_ids": "const device int*",
    }
    for dim in range(128, 2049, 128):
        for output in ("rotate", "signs"):
            ctx.capture_one(
                f"vpack_q_fwht_{output}_d{dim}",
                vp,
                lambda dim=dim, output=output: vp._build_q_center_fwht_pack_kernel(dim, output=output),
                hot_path="vpack query preparation",
                t_metal="float",
                buf_overrides={**vp_ov, "q_bits": "device uint*"},
            )
    ctx.capture_one(
        "vpack_q_fwht_pack_d512",
        vp,
        lambda: vp._build_q_center_fwht_pack_kernel(512),
        hot_path="vpack query FWHT pack",
        t_metal="float",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_gw1b_dense_d512",
        vp,
        lambda: vp._build_gw1b_dense_kernel(512, 16),
        hot_path="vpack GW1B dense search",
        t_metal="float",
        buf_overrides={
            **vp_ov,
            "q_bits": "const device uint*",
            "d_bits": "const device uint*",
            "q_norm": "const device float*",
            "q_const": "const device float*",
            "d_norms": "const device half*",
        },
    )
    ctx.capture_one(
        "vpack_pq4d_c16_dense_d512",
        vp,
        lambda: vp._build_pq4d_c16_dense_kernel(512, 16, False),
        hot_path="vpack PQ4D dense search",
        t_metal="float",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_e8_2b_dense_d512",
        vp,
        lambda: vp._build_e8_2b_dense_kernel(512, True, 16),
        hot_path="vpack E8-2b dense search",
        t_metal="float",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_l5_r4_dense_d512",
        vp,
        lambda: vp._build_l5_r4_dense_kernel(512, True, 16, "none"),
        hot_path="vpack L5-R4 dense search",
        t_metal="float",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_fp16_dense_rerank_d512",
        vp,
        lambda: vp._build_fp16_dense_rerank_batch_kernel(512),
        hot_path="vpack FP16 dense rerank",
        t_metal="half",
        buf_overrides=vp_ov,
    )
    ctx.capture_one(
        "vpack_packed10_dense_rerank_d1024",
        vp._vpack_packed10,
        lambda: vp._vpack_packed10._metal_kernel(1024),
        hot_path="vpack packed10 dense rerank",
        t_metal="float",
        buf_overrides={
            "q": "const device half*", "ids": "const device uint*", "high": "const device char*",
            "low": "const device uchar*", "scales": "const device half*", "scores": "device float*",
        },
    )
    from fast_shared import _vpack_e8_encode_metal as fused_e8
    from fast_shared import _vpack_grouped9 as grouped9

    for exact in (False, True):
        inputs = {"exponent": "const device float*"} if exact else {
            "src": "const device float*", "norms": "const device float*", "flags": "device uint*",
        }
        for dim in (128, 384, 512, 768, 1024):
            descriptor = fused_e8.kernel_spec(dim, exact=exact)
            ctx.add_captured(
                descriptor["name"], descriptor, hot_path="vpack E8 fused index build",
                t_metal="float",
                buf_overrides={
                    **inputs, "xn": "const device float*", "alphas": "const device float*",
                    "codes": "device uint*", "selected": "device half*",
                },
            )

    ctx.capture_one(
        "vpack_grouped9_dense_rerank_d1024",
        grouped9,
        lambda: grouped9.metal_kernel(1024),
        hot_path="vpack grouped9 dense rerank",
        t_metal="float",
        buf_overrides={
            "q": "const device half*", "ids": "const device uint*", "high": "const device char*",
            "low": "const device uchar*", "scales": "const device half*", "scores": "device float*",
        },
    )
    ctx.capture_one(
        "gw1b_maxsim_batch_u4_max",
        vp,
        lambda: vp._build_gw1b_maxsim_batch_kernel(512, agg_max=True),
        hot_path="vpack GW1B batched MaxSim agg=max (fs-r3b0)",
        t_metal="float",
        buf_overrides={
            **vp_ov,
            "q_bits": "const device uint*",
            "q_norm": "const device float*",
            "q_const": "const device float*",
            "d_bits": "const device uint*",
            "d_norms": "const device half*",
            "doc_offsets": "const device int*",
            "q_toks_param": "const device uint*",
            "doc_scores": "device float*",
        },
    )
    for dim in range(128, 1025, 128):
        for sb in (False, True):
            ctx.capture_one(
                f"pq4d_maxsim_lut8_d{dim}_sb{int(sb)}", vp,
                lambda dim=dim, sb=sb: vp._build_pq4d_c16_maxsim_lut_kernel(
                    dim, subtract_cb_half_n2=not sb, q_tile=8
                ),
                hot_path="PQ4D short query LUT", t_metal="float",
                buf_overrides={"T_t": "device float*"},
            )
            for agg_max in (False, True):
                ctx.capture_one(
                    f"pq4d_maxsim_q8_d{dim}_sb{int(sb)}_max{int(agg_max)}", vp,
                    lambda dim=dim, sb=sb, agg_max=agg_max: vp._build_pq4d_c16_maxsim_q8_kernel(
                        dim, use_scale_bias=sb, agg_max=agg_max
                    ),
                    hot_path="PQ4D short query scorer", t_metal="float",
                    buf_overrides={
                        **vp_ov, "scale_bias": "const device half*",
                        "q_toks_param": "const device uint*", "doc_scores": "device float*",
                    },
                )
    ctx.capture_one(
        "pq4d_c16_maxsim_q16_max",
        vp,
        lambda: vp._build_pq4d_c16_maxsim_kernel(512, use_scale_bias=False, agg_max=True),
        hot_path="vpack PQ4D batched MaxSim agg=max (fs-r3b0)",
        t_metal="float",
        buf_overrides={
            **vp_ov,
            "T_t": "const device float*",
            "q_const": "const device float*",
            "codes": "const device uint*",
            "doc_offsets": "const device int*",
            "q_toks_param": "const device uint*",
            "doc_scores": "device float*",
        },
    )
    for qt in (16, 32):
        for dim in (128, 512, 768, 1024, 2048):
            ctx.capture_one(
                f"vpack_fp16_maxsim_rerank_qt{qt}_d{dim}",
                vp,
                lambda dim=dim, qt=qt: vp._build_fp16_maxsim_rerank_kernel(dim, q_tile=qt),
                hot_path="vpack FP16 MaxSim rerank MMA (fs-ux5e)",
                t_metal="half",
                buf_overrides={
                    **vp_ov,
                    "Q_f16": "const device half*",
                    "doc_toks_f16": "const device half*",
                    "doc_offsets": "const device int*",
                    "cand_docs": "const device uint*",
                    "q_toks_param": "const device uint*",
                    "cand_scores": "device float*",
                },
            )
    for dim in range(128, 2049, 128):
        for tile in (16, 32):
            ctx.capture_one(
                f"vpack_grouped9_maxsim_qt{tile}_d{dim}", vp,
                lambda dim=dim, tile=tile: vp._build_fp16_maxsim_rerank_kernel(dim, tile, grouped9=True),
                hot_path="grouped9 MaxSim shortlist refinement", t_metal="half",
                buf_overrides={
                    "Q_f16": "const device half*", "high": "const device char*", "low": "const device uchar*",
                    "scales": "const device half*", "doc_offsets": "const device int*",
                    "cand_docs": "const device uint*", "q_toks_param": "const device uint*",
                    "cand_scores": "device float*",
                },
            )
    ctx.capture_one(
        "vpack_fp16_maxsim_sims_reduce",
        vp,
        lambda: vp._build_fp16_maxsim_sims_reduce_kernel(),
        hot_path="vpack FP16 MaxSim sims reduce (fs-ux5e)",
        t_metal="half",
        buf_overrides={
            **vp_ov,
            "sims_f16": "const device half*",
            "doc_offsets": "const device int*",
            "params": "const device uint*",
            "doc_scores": "device float*",
        },
    )


def _collect_fast_shared_weighted_cvp(ctx: _CollectorCtx) -> None:
    from fast_shared import weighted_cvp as wc

    wc_ov = {
        "w": "const device float*",
        "w_in": "const device float*",
        "om_cvp": "const device float*",
        "om_ev": "const device float*",
        "alphas": "const device float*",
        "params": "const device uint*",
        "codes": "device uint*",
        "scales": "device half*",
        "out_fused": "device uint*",
    }
    for bits in (2, 3):
        ctx.capture_one(
            f"e8_weighted_cvp_{bits}b",
            wc,
            lambda bits=bits: wc._get_e8_weighted_metal_kernel(bits),
            hot_path="E8 Hessian-weighted CVP",
            t_metal="float",
            buf_overrides=wc_ov,
        )
    ctx.capture_one(
        "e8_2b_wc1_c_weighted_cvp",
        wc,
        lambda: wc._get_e8_wc1_c_weighted_metal_kernel(),
        hot_path="E8-2b wc1_c weighted CVP",
        t_metal="float",
        buf_overrides=wc_ov,
    )
    ctx.capture_one(
        "l5_r4_weighted_cvp",
        wc,
        lambda: wc._get_l5_r4_weighted_metal_kernel(use_subgain=True, num_sg=4),
        hot_path="L5-R4 weighted CVP",
        t_metal="float",
        buf_overrides=wc_ov,
    )
    ctx.capture_one(
        "l5_r4_stacked_wcvp_dg1",
        wc,
        lambda: wc._get_l5_stacked_metal_kernel(box_bits=4, dual_grid=True, symmetric=True, use_subgain=True, num_sg=4),
        hot_path="L5 stacked weighted CVP",
        t_metal="float",
        buf_overrides=wc_ov,
    )


def _collect_fast_shared_xor_trellis_metal(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_shared import xor_trellis_metal as xt

    xt_ov = {"pal_dev": "const device half2*", "packed": "const device uint*", "meta": "const device uint*"}
    for rn in (1, 2):
        for dtag, tm in (("bf16", "bfloat16_t"), ("fp16", "half")):
            ctx.capture_one(
                f"xort_qmv_L14_rn{rn}_{dtag}",
                xt,
                lambda rn=rn, dtag=dtag: xt._get_qmv_kernel(
                    mx, L=14, lut_kind="dev_h2", k_lanes=8, rn=rn, tg_simds=4, k_aligned=True, dtype_tag=dtag
                ),
                hot_path="XOR-Trellis 2.25bpw M=1 QMV",
                t_metal=tm,
                buf_overrides=xt_ov,
            )
    ctx.capture_one(
        "xort_dequant_L14_bf16",
        xt,
        lambda: xt._get_dequant_kernel(mx, L=14, k_aligned=True, dtype_tag="bf16"),
        hot_path="XOR-Trellis M>1 decoupled dequant",
        t_metal="bfloat16_t",
        buf_overrides=xt_ov,
    )
    for L in (12, 14):
        ctx.capture_one(
            f"xort_viterbi_L{L}",
            xt,
            lambda L=L: xt._get_viterbi_kernel(mx, L=L),
            hot_path="XOR-Trellis Viterbi quantizer",
            t_metal="float",
            buf_overrides={
                "w_in": "const device float*",
                "omega_in": "const device float*",
                "decoded_states": "const device float*",
                "params": "const device uint*",
                "recon_out": "device float*",
                "codes_out": "device uchar*",
                "bnd_out": "device uint*",
                "bp_out": "device uchar*",
            },
        )

    for L in (12, 14, 16):
        for k_al in (True, False):
            for dtag, tm in (("bf16", "bfloat16_t"), ("f16", "half")):
                ctx.capture_one(
                    f"xort_g128_dequant_active_l{L}_al{int(k_al)}_{dtag}",
                    xt,
                    lambda L=L, k_al=k_al, dtag=dtag: xt._get_dequant_active_kernel(
                        mx, L=L, k_aligned=k_al, dtype_tag=dtag
                    ),
                    hot_path="XOR-Trellis active-expert MoE dequant (fs-qgwm A3)",
                    t_metal=tm,
                    buf_overrides={
                        "packed": "const device uint*",
                        "meta": "const device uint*",
                        "active_experts": "const device uint*",
                        "params": "const device uint*",
                    },
                )


def _collect_fast_gemma4_kernels(ctx: _CollectorCtx) -> None:
    import mlx.core as mx  # noqa: PLC0415
    from fast_gemma4 import kernels as g4k

    g4_ov_i8 = {
        "q": "const device bfloat16_t*",
        "k_sys": "const device bfloat16_t*",
        "v_sys": "const device bfloat16_t*",
        "k_doc": "const device int8_t*",
        "v_doc": "const device int8_t*",
        "k_s_doc": "const device half*",
        "v_s_doc": "const device half*",
        "off_b": "const device int*",
        "slot_idx": "const device int*",
        "meta": "const device int*",
        "o_part": "device bfloat16_t*",
        "ml_part": "device float*",
    }
    g4_ov_bf16 = {
        "q": "const device bfloat16_t*",
        "k_sys": "const device bfloat16_t*",
        "v_sys": "const device bfloat16_t*",
        "k_doc": "const device bfloat16_t*",
        "v_doc": "const device bfloat16_t*",
        "off_b": "const device int*",
        "slot_idx": "const device int*",
        "meta": "const device int*",
        "o_part": "device bfloat16_t*",
        "ml_part": "device float*",
    }
    for label, fn_call, ov in (
        ("g4_prefix_slot_part_d256_i8", lambda: g4k._get_prefix_slot_part_kernel(256, 8, 1, True, False), g4_ov_i8),
        ("g4_prefix_slot_part_d512_i8", lambda: g4k._get_prefix_slot_part_kernel(512, 8, 1, True, False), g4_ov_i8),
        ("g4_prefix_slot_part_d256_bf16", lambda: g4k._get_prefix_slot_part_kernel(256, 8, 1, False, False), g4_ov_bf16),
        ("g4_prefix_ragged_part_d256", lambda: g4k._get_prefix_ragged_part_kernel(256, 8, 1, False), g4_ov_bf16),
        ("g4_slot_reduce_vec4_d256", lambda: g4k._get_slot_reduce_kernel_vec4(256, 8), {"o_part": "const device bfloat16_t*", "ml_part": "const device float*", "out": "device bfloat16_t*"}),
        ("g4_prefix_ragged_reduce_q8", lambda: g4k._get_prefix_ragged_reduce_kernel(8), {"o_part": "const device bfloat16_t*", "ml_part": "const device float*", "out": "device bfloat16_t*"}),
        ("g4_ragged_qkv_d256", lambda: g4k._get_ragged_qkv_kernel(256, 8, 1, False), {}),
        ("g4_ragged_q_d256", lambda: g4k._get_ragged_q_kernel(256, 8), {}),
        ("g4_ragged_kv_only_d256", lambda: g4k._get_ragged_kv_only_kernel(256, 1, False), {}),
        (
            "g4_quantize_kv_pair_d256",
            lambda: g4k._get_quantize_kv_pair_kernel(256),
            {
                "k_in": "const device bfloat16_t*",
                "v_in": "const device bfloat16_t*",
                "k_q": "device int8_t*",
                "v_q": "device int8_t*",
                "k_s": "device half*",
                "v_s": "device half*",
            },
        ),
        ("g4_softcap_argmax", lambda: g4k._get_softcap_argmax_telem_kernel(262144, 262144, 30.0, False), {"raw_lg": "const device bfloat16_t*", "out_idx": "device int*", "stats": "device float*"}),
    ):
        ctx.capture_one(
            label,
            g4k,
            fn_call,
            hot_path="Gemma-4 decode/prefill hot path",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=ov,
        )
    # Also capture mqa_sdpa_keqv_v_only_slot (VarA_v3c) via _CaptureStop
    q_d = mx.zeros((1, 1, 8, 512), dtype=mx.bfloat16, stream=mx.cpu)
    v_sys = mx.zeros((8, 512), dtype=mx.bfloat16, stream=mx.cpu)
    v_doc = mx.zeros((1, 8, 1, 512), dtype=mx.bfloat16, stream=mx.cpu)
    w_kn = mx.zeros((512,), dtype=mx.bfloat16, stream=mx.cpu)
    inv_freq = mx.zeros((64,), dtype=mx.float32, stream=mx.cpu)
    off_b = mx.zeros((1,), dtype=mx.int32, stream=mx.cpu)
    slot_idx = mx.zeros((1,), dtype=mx.int32, stream=mx.cpu)
    meta = mx.zeros((8,), dtype=mx.int32, stream=mx.cpu)
    ctx.capture_one(
        "g4_mqa_sdpa_keqv_v_only_slot_d512",
        g4k,
        lambda: g4k.mqa_sdpa_keqv_v_only_slot(q_d, v_sys, v_doc, w_kn, inv_freq, off_b, slot_idx, 4, meta),
        hot_path="Gemma-4 VarA_v3c keqv v_only slot SDPA",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            **g4_ov_bf16,
            "q_in": "const device bfloat16_t*",
            "w_kn": "const device bfloat16_t*",
            "inv_freq": "const device float*",
            "v_s_doc": "const device half*",
            "o_part": "device bfloat16_t*",
        },
        stop_after=1,
    )


def _collect_fast_gemma4_block_isolated(ctx: _CollectorCtx) -> None:
    from fast_gemma4 import block_isolated as bi

    bi_ov = {
        "qkv": "const device bfloat16_t*",
        "q_in": "const device bfloat16_t*",
        "kv": "const device bfloat16_t*",
        "wq": "const device bfloat16_t*",
        "wk": "const device bfloat16_t*",
        "inv_freq": "const device float*",
        "pos_ids": "const device int*",
        "eps": "const device float*",
        "q_out": "device bfloat16_t*",
        "k_out": "device bfloat16_t*",
        "v_out": "device bfloat16_t*",
    }
    ctx.capture_one(
        "bi_pos_qkv_d256_q8_kv1",
        bi,
        lambda: bi._get_pos_qkv_kernel(256, 8, 1, False),
        hot_path="Gemma-4 block-isolated pos QKV",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=bi_ov,
    )
    ctx.capture_one(
        "bi_pos_q_d256_q8",
        bi,
        lambda: bi._get_pos_q_kernel(256, 8),
        hot_path="Gemma-4 block-isolated pos Q",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=bi_ov,
    )
    ctx.capture_one(
        "bi_pos_kv_only_d256_kv1",
        bi,
        lambda: bi._get_pos_kv_only_kernel(256, 1, False),
        hot_path="Gemma-4 block-isolated pos KV-only",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides=bi_ov,
    )


def _collect_fast_qwen4_qsa_prefill(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import _qsa_prefill as qp

    qp_td = {"T": "bfloat16_t", "SPARSE": "true", "RATIO": "4", "TOPK": "512", "KV_HEADS": "2", "NUM_SPLITS": "1"}
    ctx.capture_one(
        "qsa_prefill_base",
        qp,
        lambda: qp._kernel(),
        hot_path="Qwen4 QSA prefill base",
        t_metal="bfloat16_t",
        template_defs=qp_td,
    )
    for bits in (4, 8):
        ctx.capture_one(
            f"qsa_prefill_q{bits}",
            qp,
            lambda b=bits: qp._quant_kernel(b, False),
            hot_path="Qwen4 QSA prefill quantized",
            t_metal="bfloat16_t",
            template_defs=qp_td,
        )
    ctx.capture_one(
        "qsa_prefill_splitk_reduce",
        qp,
        lambda: qp._splitk_reduce_kernel(),
        hot_path="Qwen4 QSA prefill Split-K reduce",
        t_metal="bfloat16_t",
        template_defs=qp_td,
    )
    ctx.capture_one(
        "qsa_prefill_gqa8_bf16",
        qp,
        lambda: qp._gqa8_bf16_kernel(False),
        hot_path="Qwen4 QSA prefill GQA8 BF16",
        t_metal="bfloat16_t",
        template_defs=qp_td,
    )
    for bits in (4, 8):
        ctx.capture_one(
            f"qsa_prefill_gqa8_q{bits}",
            qp,
            lambda b=bits: qp._gqa8_quant_kernel(b, False),
            hot_path="Qwen4 QSA prefill GQA8 quantized",
            t_metal="bfloat16_t",
            template_defs=qp_td,
        )
    for b, nsg in ((16, 4), (8, 4), (4, 2)):
        ctx.capture_one(
            f"qsa_prefill_mma_b{b}_sg{nsg}",
            qp,
            lambda b=b, nsg=nsg: qp._gqa8_mma_kernel(b, nsg),
            hot_path="Qwen4 QSA MMA prefill (fs-nje0)",
            t_metal="bfloat16_t",
            template_defs=qp_td,
        )


def _collect_fast_qwen4_qsa(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import qsa

    ctx.capture_one(
        "qwen4_mrope",
        qsa,
        lambda: qsa._rotary_kernel(),
        hot_path="Qwen4 MRoPE",
        t_metal="bfloat16_t",
        template_defs={"ACT": "bfloat16_t", "HALF": "32", "MULTI": "false"},
        buf_overrides={
            "x": "const device bfloat16_t*",
            "positions": "const device int*",
            "freq": "const device float*",
            "selector": "const device int*",
            "y": "device bfloat16_t*",
        },
    )


def _collect_fast_qwen4_decode_kernels(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import _decode_kernels as q4d

    q4d_td = {
        "T": "bfloat16_t",
        "EPS_BITS": "0x358637bdu",
        "WIDTH": "2048",
        "STREAMS": "4",
        "EXPERTS": "8",
        "TOPK": "8",
        "NUM_EXPERTS": "128",
        "SHARED_DIM": "512",
        "IN_D": "2048",
        "OUT_D": "512",
        "HEADS": "16",
        "KV_HEADS": "2",
        "HEAD_DIM": "256",
        "ROT_DIM": "64",
        "GROUP_SIZE": "64",
        "BITS": "4",
    }
    q4d_ov = {
        "hyper": "const device bfloat16_t*",
        "norm_w": "const device bfloat16_t*",
        "branch": "const device bfloat16_t*",
        "gates": "const device float*",
        "expert": "const device bfloat16_t*",
        "scores": "const device float*",
        "shared": "const device bfloat16_t*",
        "shared_gate": "const device float*",
        "inv_order": "const device int*",
        "logits": "const device float*",
        "x": "const device bfloat16_t*",
        "sg_w": "const device bfloat16_t*",
        "weight": "const device uint*",
        "scales": "const device bfloat16_t*",
        "biases": "const device bfloat16_t*",
        "normed": "device bfloat16_t*",
        "written": "device bfloat16_t*",
        "indices": "device int*",
        "stats": "device float*",
        "low": "device bfloat16_t*",
        "inject": "device bfloat16_t*",
        "mixed": "device bfloat16_t*",
        "up": "const device bfloat16_t*",
        "y": "const device bfloat16_t*",
        "z": "const device bfloat16_t*",
        "w": "const device bfloat16_t*",
        "out": "device bfloat16_t*",
        "q_gate": "const device bfloat16_t*",
        "k_raw": "const device bfloat16_t*",
        "q_scale": "const device bfloat16_t*",
        "k_scale": "const device bfloat16_t*",
        "inv_freq": "const device float*",
        "pos_arr": "const device int*",
        "q_out": "device bfloat16_t*",
        "gate_out": "device bfloat16_t*",
        "k_out": "device bfloat16_t*",
        "attn_out": "const device bfloat16_t*",
        "gate": "const device bfloat16_t*",
        "blocks": "const device int*",
        "complete": "const device int*",
        "ends": "const device int*",
        "padding": "const device int*",
        "params": "const device int*",
    }
    for kname in (
        "hc_norm",
        "hc_write_norm",
        "moe_write_norm",
        "moe_write_norm_fp32",
        "moe_route_fp32",
        "moe_write_norm_t_fp32",
        "moe_write_only_t_fp32",
        "hc_down_inject",
        "hc_up_mix",
        "gdn_rms_gate",
        "moe_route",
        "qsa_prep",
        "qsa_gate",
        "hc_read_t",
        "hc_write_norm_t",
        "moe_write_norm_t",
        "moe_write_only_t",
        "qsa_build_mask",
    ):
        ov = dict(q4d_ov)
        if kname in ("hc_down_inject", "hc_up_mix", "hc_read_t"):
            ov["normed"] = "const device bfloat16_t*"
        if kname == "hc_up_mix":
            ov["low"] = "const device bfloat16_t*"
        if kname == "moe_route":
            ov["scores"] = "device bfloat16_t*"
            ov["shared_gate"] = "device bfloat16_t*"
        if kname in (
            "moe_write_norm",
            "moe_write_norm_fp32",
            "moe_write_norm_t",
            "moe_write_norm_t_fp32",
            "moe_write_only_t",
            "moe_write_only_t_fp32",
            "hc_write_norm_t",
        ):
            ov["gates"] = "const device bfloat16_t*"
        if kname in ("moe_write_norm", "moe_write_norm_t", "moe_write_only_t"):
            ov["scores"] = "const device bfloat16_t*"
            ov["shared_gate"] = "const device bfloat16_t*"
        if kname == "qsa_prep":
            ov["q_scale"] = "const device float*"
            ov["k_scale"] = "const device float*"
        if kname == "qsa_build_mask":
            ov["out"] = "device bfloat16_t*"
        ctx.capture_one(
            f"q4_b1_{kname}",
            q4d,
            lambda kn=kname: q4d._kernel(kn),
            hot_path="Qwen4 B=1 decode fused kernel",
            t_metal="bfloat16_t",
            template_defs=q4d_td,
            buf_overrides=ov,
        )


def _collect_fast_qwen4_head(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import _head as q4h

    ctx.capture_one(
        "bf16_output_tiles",
        q4h,
        lambda: q4h._bf16_tiles_kernel(),
        hot_path="Qwen4 BF16 LM-head tile argmax",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "TELEMETRY": "true", "MASKED": "true"},
        buf_overrides={
            "x": "const device bfloat16_t*",
            "weight": "const device bfloat16_t*",
            "allowed": "const device uchar*",
            "winner": "device int*",
            "summary": "device float*",
        },
    )
    for nr in (1, 4):
        ctx.capture_one(
            f"q6_g64_argmax_r{nr}_d2048",
            q4h,
            lambda nr=nr: q4h._q6_g64_argmax_rows_kernel(nr, 2048),
            hot_path="Qwen4 Q6 LM-head fused argmax",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t", "ACTIVE_ROWS": "262144"},
            buf_overrides={
                "x": "const device bfloat16_t*",
                "weight": "const device uint*",
                "scales": "const device bfloat16_t*",
                "biases": "const device bfloat16_t*",
                "tile_winners": "device int*",
                "tile_scores": "device float*",
            },
        )


def _collect_fast_qwen4_qsa_indexer_metal(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import _qsa_indexer_metal as qim

    ctx.capture_one(
        "qsa_indexer_score_bf16_mma",
        qim,
        lambda: qim._build_qsa_indexer_score_bf16_mma_kernel(),
        hot_path="Qwen4 QSA BF16 MMA indexer",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t"},
        buf_overrides={
            "Q": "const device bfloat16_t*",
            "K": "const device bfloat16_t*",
            "complete": "const device int*",
            "scores": "device float*",
        },
    )


def _collect_fast_qwen4_ple(ctx: _CollectorCtx) -> None:
    from fast_qwen4 import ple

    ctx.capture_one(
        "qwen4_ple_depthwise",
        ple,
        lambda: ple._conv_kernel(),
        hot_path="Qwen4 PLE depthwise conv",
        t_metal="bfloat16_t",
        template_defs={"ACT": "bfloat16_t", "K": "4", "D": "1"},
        buf_overrides={"x": "const device bfloat16_t*", "weight": "const device bfloat16_t*", "out": "device bfloat16_t*"},
    )


def _collect_fast_pplx_gpu(ctx: _CollectorCtx) -> None:
    from fast_pplx import gpu as pg

    pg_ov = {
        "q": "const device float*",
        "k": "const device float*",
        "v": "const device float*",
        "g": "const device float*",
        "beta": "const device float*",
        "state_in": "const device float*",
        "state_out": "device float*",
        "state_q_in": "const device int8_t*",
        "state_q_out": "device int8_t*",
        "state_s_in": "const device bfloat16_t*",
        "state_s_out": "device bfloat16_t*",
        "state_codes_in": "const device int8_t*",
        "state_codes_out": "device int8_t*",
        "state_scales_in": "const device bfloat16_t*",
        "state_scales_out": "device bfloat16_t*",
        "mask": "const device int*",
        "flags": "const device uchar*",
        "seg_id": "const device int*",
        "y": "device float*",
        "state": "const device float*",
        "Rows_arr": "const device int*",
        "codes": "device int8_t*",
        "scales": "device bfloat16_t*",
        "x": "const device float*",
        "z": "const device float*",
        "w": "const device float*",
        "eps_arr": "const device float*",
        "out": "device float*",
        "gate_up": "const device float*",
        "conv_state_in": "const device float*",
        "conv_w": "const device float*",
        "inv_scale": "const device float*",
        "T_arr": "const device int*",
        "NBlk_arr": "const device int*",
        "q_out": "device float*",
        "k_out": "device float*",
        "v_out": "device float*",
        "conv_state_out": "device float*",
        "QKV": "const device float*",
        "Wq": "const device float*",
        "Wk": "const device float*",
        "C": "const device float*",
        "S_sin": "const device float*",
        "Eps": "const device float*",
        "Dims": "const device int*",
        "Q": "device float*",
        "K": "device float*",
        "V": "device float*",
        "Gate": "device float*",
    }
    pg_td = {
        "InT": "float",
        "StT": "float",
        "OutT": "float",
        "StInT": "float",
        "StOutT": "float",
        "WgtT": "float",
        "Hv": "16",
        "Hk": "8",
        "Dk": "128",
        "Dv": "128",
        "TILE_ROWS": "4",
        "TG_DV": "16",
    }
    ctx.capture_one(
        "pplx_gdn_step",
        pg,
        lambda: pg._make_gated_delta_kernel(False),
        hot_path="pplx GDN step",
        t_metal="float",
        template_defs=pg_td,
        buf_overrides={**pg_ov, "T": "const constant int&"},
    )
    for seg, si8 in ((False, False), (True, False), (False, True)):
        ctx.capture_one(
            f"pplx_gdn_staged_seg{int(seg)}_i8{int(si8)}",
            pg,
            lambda seg=seg, si8=si8: pg._make_gated_delta_staged_kernel(segmented=seg, state_i8=si8),
            hot_path="pplx GDN staged shared",
            t_metal="float",
            template_defs=pg_td,
            buf_overrides=pg_ov,
        )
    ctx.capture_one(
        "pplx_gdn_state_quant_i8",
        pg,
        lambda: pg._make_gdn_state_quantize_i8_kernel(),
        hot_path="pplx GDN state quant",
        t_metal="float",
        template_defs={"InT": "float", "Dk": "128"},
        buf_overrides=pg_ov,
    )
    ctx.capture_one(
        "pplx_gdn_state_dequant_i8",
        pg,
        lambda: pg._make_gdn_state_dequantize_i8_kernel(),
        hot_path="pplx GDN state dequant",
        t_metal="float",
        template_defs={"OutT": "float", "Dk": "128"},
        buf_overrides={**pg_ov, "codes": "const device int8_t*", "scales": "const device bfloat16_t*", "state": "device float*"},
    )
    ctx.capture_one(
        "pplx_conv_silu_qknorm",
        pg,
        lambda: pg._make_conv_silu_qknorm_kernel(),
        hot_path="pplx conv+silu+qknorm",
        t_metal="float",
        template_defs={"InT": "float", "StInT": "float", "StOutT": "float", "WgtT": "float", "Hk": "8", "Hv": "16", "Dk": "128", "Dv": "128", "T_BLK": "16"},
        buf_overrides=pg_ov,
    )
    ctx.capture_one(
        "pplx_rms_norm_f32",
        pg,
        lambda: pg._make_rms_norm_kernel(),
        hot_path="pplx RMSNorm",
        t_metal="float",
        template_defs={"T": "float", "WgtT": "float", "D": "1024"},
        buf_overrides=pg_ov,
    )
    ctx.capture_one(
        "pplx_gated_rms_norm_f32",
        pg,
        lambda: pg._make_gated_rms_norm_kernel(),
        hot_path="pplx gated RMSNorm",
        t_metal="float",
        template_defs={"T": "float", "WgtT": "float", "D": "128"},
        buf_overrides=pg_ov,
    )
    ctx.capture_one(
        "pplx_swiglu_split_x4",
        pg,
        lambda: pg._make_swiglu_split_kernel(),
        hot_path="pplx SwiGLU split",
        t_metal="float",
        template_defs={"T": "float", "H": "3072"},
        buf_overrides=pg_ov,
    )
    ctx.capture_one(
        "pplx_qkv_norm_rope",
        pg,
        lambda: pg._get_pplx_qkv_norm_rope_kernel(),
        hot_path="pplx QKV+norm+RoPE",
        t_metal="float",
        template_defs={"T": "float"},
        buf_overrides=pg_ov,
    )


def _collect_fast_qwen3_rolling(ctx: _CollectorCtx) -> None:
    from fast_qwen3 import rolling as q3r

    q3_ov = {
        "q": "const device bfloat16_t*",
        "k_buf": "const device bfloat16_t*",
        "v_buf": "const device bfloat16_t*",
        "slot_ids": "const device int*",
        "valid_lens": "const device int*",
        "params": "const device int*",
        "scale_arr": "const device float*",
        "o_part": "device float*",
        "ml_part": "device float*",
        "out": "device bfloat16_t*",
    }
    ctx.capture_many(
        q3r,
        lambda: q3r._get_flash_decode_kernels(),
        hot_path="Qwen3 rolling FlashDecode",
        t_metal="bfloat16_t",
        template_defs={"T": "bfloat16_t", "N_Q": "16", "N_KV": "4", "HD": "128"},
        buf_overrides=q3_ov,
        per_name_overrides={
            "fast_qwen3_flash_decode_split_p2": {
                "buf_overrides": {"o_part": "const device float*", "ml_part": "const device float*"}
            }
        },
    )


def _collect_fast_gpt_oss_kernels(ctx: _CollectorCtx) -> None:
    from fast_gpt_oss import kernels as gok

    go_ov = {
        "X": "const device bfloat16_t*",
        "W": "const device bfloat16_t*",
        "Params": "const device int*",
        "Out": "device half*",
        "OutF16": "device half*",
        "OutBF16": "device bfloat16_t*",
        "OutF32": "device float*",
        "QKV": "const device half*",
        "Pos": "const device int*",
        "Freqs": "const device float*",
        "MScale": "const device float*",
        "Q": "const device half*",
        "K": "const device half*",
        "V": "const device half*",
        "K_sys": "const device half*",
        "V_sys": "const device half*",
        "K_suf": "const device half*",
        "V_suf": "const device half*",
        "K_swa": "const device half*",
        "V_swa": "const device half*",
        "O_sys": "const device float*",
        "LSE_sys": "const device float*",
        "Sinks": "const device float*",
        "SufLens": "const device int*",
        "SwaInitLens": "const device int*",
        "Inds": "const device int*",
        "Scores": "const device float*",
        "NTokArr": "const device int*",
        "TokIdx": "const device int*",
        "SlotIdx": "const device int*",
        "RWeights": "const device float*",
        "HotMeta": "const device int*",
        "ColdMeta": "const device int*",
        "MetaCounts": "const device int*",
        "Wgu": "const device uint*",
        "Sgu": "const device uchar*",
        "Bgu": "const device half*",
        "Wd": "const device uint*",
        "Sd": "const device uchar*",
        "Bd": "const device half*",
        "MidOut": "const device half*",
        "YSlots": "const device half*",
        "H": "const device bfloat16_t*",
        "HOut": "device bfloat16_t*",
    }
    per_ov = {
        "yarn_rope_split_b": {"buf_overrides": {"Q": "device half*", "K": "device half*", "V": "device half*"}},
        "hydragen_p1_mma": {"buf_overrides": {"O_sys": "device half*", "LSE_sys": "device float*"}},
        "hydragen_p2_varlen": {"buf_overrides": {"O_sys": "const device half*", "LSE_sys": "const device float*"}},
        "moe_build_tiles": {
            "buf_overrides": {
                "TokIdx": "device int*",
                "SlotIdx": "device int*",
                "RWeights": "device float*",
                "HotMeta": "device int*",
                "ColdMeta": "device int*",
                "MetaCounts": "device int*",
            }
        },
        "moe_batch_gu_unified": {"buf_overrides": {"X": "const device half*", "MidOut": "device half*"}},
        "moe_batch_dn_unified": {"buf_overrides": {"YSlots": "device half*"}},
    }
    ctx.capture_many(
        gok,
        lambda: gok.build_kernels(include_apple10_nax=False),
        hot_path="GPT-OSS 20B MoE/Hydragen/SWA",
        t_metal="half",
        buf_overrides=go_ov,
        per_name_overrides=per_ov,
    )
    # Also register Apple10 NAX kernels from GPT-OSS (skipped cleanly on Apple9)
    nax_common_ov = {
        **go_ov,
        "Params": "const device uint*",
        "Inds": "const device uint*",
        "Scores": "const device float*",
        "TokIdx": "const device uint*",
        "SlotIdx": "const device uint*",
        "RWeights": "const device float*",
        "TileMeta": "const device uint*",
        "TileCount": "const device uint*",
        "X": "const device bfloat*",
        "Wgu": "const device uint*",
        "Sgu": "const device uchar*",
        "Bgu": "const device half*",
        "Wdn": "const device uint*",
        "Sdn": "const device uchar*",
        "Bdn": "const device half*",
        "MidOut": "const device bfloat*",
        "YSlots": "device float*",
    }
    nax_per_ov: dict[str, dict[str, Any]] = {
        "hydragen_p1_nax": {
            "t_metal": "half",
            "buf_overrides": {
                "Q": "const device half*",
                "K_sys": "const device half*",
                "V_sys": "const device half*",
                "Params": "const device uint*",
                "O_sys": "device half*",
                "LSE_sys": "device float*",
            },
        },
        "moe_build_nax_tiles": {
            "t_metal": "uint",
            "buf_overrides": {
                "Inds": "const device uint*",
                "Scores": "const device float*",
                "Params": "const device uint*",
                "TokIdx": "device uint*",
                "SlotIdx": "device uint*",
                "RWeights": "device float*",
                "TileMeta": "device uint*",
                "TileCount": "device uint*",
            },
        },
        "moe_gu_swiglu_nax_bm32_bn16": {
            "t_metal": "bfloat",
            "buf_overrides": {"MidOut": "device bfloat*"},
        },
        "moe_gu_swiglu_nax_bm64_bn32": {
            "t_metal": "bfloat",
            "buf_overrides": {"MidOut": "device bfloat*"},
        },
        "moe_dn_nax_bm32": {
            "t_metal": "bfloat",
            "buf_overrides": {"MidOut": "const device bfloat*", "YSlots": "device float*"},
        },
        "moe_dn_nax_bm64": {
            "t_metal": "bfloat",
            "buf_overrides": {"MidOut": "const device bfloat*", "YSlots": "device float*"},
        },
    }
    saved_nax = _snapshot_and_clear_module_caches(gok)
    try:
        all_nax = _capture_kernels(lambda: gok.build_kernels(include_apple10_nax=True))
    finally:
        _restore_and_scrub_module(gok, saved_nax)
    base_names = {s.label for s in ctx.specs}
    for rec in all_nax:
        nm = str(rec["name"])
        if nm not in base_names:
            extra = nax_per_ov.get(nm, {})
            eff_ov = dict(nax_common_ov)
            eff_ov.update(extra.get("buf_overrides", {}))
            ctx.add_captured(
                nm,
                rec,
                hot_path="GPT-OSS Apple10 NAX",
                t_metal=str(extra.get("t_metal", "bfloat")),
                buf_overrides=eff_ov,
                min_gpu_generation="apple10",
                requires_metal4=True,
            )


def _collect_fast_bge_small_gpu(ctx: _CollectorCtx) -> None:
    from fast_bge_small import gpu as bg

    bge_path = ctx.repo_root / "packages" / "fast-bge-small" / "src" / "fast_bge_small" / "gpu.py"
    recs = _capture_module_import_kernels("fast_bge_small.gpu", bge_path)
    ov_map: dict[str, dict[str, str]] = {
        "bge_embed_packed_ln_f16": {
            "tok_ids": "const device int*",
            "pos_ids": "const device int*",
            "W_wt0": "const device half*",
            "W_pos": "const device half*",
            "W_ln": "const device half*",
            "B_ln": "const device half*",
            "Y": "device half*",
        },
        "bge_fast_ln_384_f16": {"X": "const device half*", "W": "const device half*", "B": "const device half*", "Y": "device half*"},
        "bge_final_ln_l2_f32": {"X": "const device half*", "W": "const device half*", "B": "const device half*", "Y": "device float*"},
        "bge_varlen_fa32_d32_opt": {"QKV": "const device half*", "tiles": "const device int*", "Out": "device half*"},
        "bge_cls_attn_d32_f16": {"Q_cls": "const device half*", "KV": "const device half*", "doc_bounds": "const device int*", "Out": "device half*"},
    }
    seen_bge: set[str] = set()
    for rec in recs:
        nm = str(rec["name"])
        # On Apple10 hosts, module import also instantiates `_FA32_MPP_32x64_KERNEL`;
        # skip it here because we explicitly capture it below with Apple10 caps & exact overrides.
        if nm == "bge_varlen_fa32_mpp_32x64" or nm in seen_bge:
            continue
        seen_bge.add(nm)
        is_mpp = "mpp" in nm or "<MetalPerformancePrimitives/" in str(rec.get("header", ""))
        ctx.add_captured(
            nm,
            rec,
            hot_path="BGE-small packed GPU encoder",
            t_metal="half",
            buf_overrides=ov_map.get(nm, {"A": "const device half*", "B": "const device half*", "Bias": "const device half*", "Res": "const device half*", "C": "device half*"}),
            requires_metal4=is_mpp,
        )
    # Apple10 NAX FA32 MPP kernel
    ctx.capture_one(
        "bge_varlen_fa32_mpp_32x64",
        bg,
        lambda: bg._build_fa32_mpp_32x64_kernel(caps={"metal4": True, "apple10": True, "macos_version": (26, 6)}),
        hot_path="BGE-small Apple10 NAX FA32 MPP",
        t_metal="half",
        buf_overrides={"QKV": "const device half*", "tiles": "const device int*", "Out": "device half*"},
        min_gpu_generation="apple10",
        requires_metal4=True,
    )


def _collect_fast_embeddinggemma_2_gpu(ctx: _CollectorCtx) -> None:
    eg_path = ctx.repo_root / "packages" / "fast-embeddinggemma-2" / "src" / "fast_embeddinggemma_2" / "gpu.py"
    recs = _capture_module_import_kernels("fast_embeddinggemma_2.gpu", eg_path)
    ov_common = {
        "A": "const device half*",
        "B": "const device half*",
        "PLI": "const device half*",
        "QKV": "const device half*",
        "Wq": "const device half*",
        "Wk": "const device half*",
        "C": "const device half*",
        "S": "const device half*",
        "Q": "device half*",
        "K": "device half*",
        "V": "device half*",
        "H": "const device half*",
        "Sub": "const device half*",
        "W_post": "const device half*",
        "W_next": "const device half*",
        "Scalar": "const device half*",
        "Y_res": "device half*",
        "Y_norm": "device half*",
        "Ho": "const device half*",
        "SegStarts": "const device int*",
        "SegLens": "const device int*",
        "Out": "device float*",
    }
    seen_eg: set[str] = set()
    for rec in recs:
        nm = str(rec["name"])
        if nm in seen_eg:
            continue
        seen_eg.add(nm)
        is_mpp = "<MetalPerformancePrimitives/" in str(rec.get("header", ""))
        ov = dict(ov_common)
        if "C" in rec.get("output_names", ()):
            ov["C"] = "device half*"
        ctx.add_captured(
            nm,
            rec,
            hot_path="EmbeddingGemma-2 GPU encoder",
            t_metal="half",
            buf_overrides=ov,
            requires_metal4=is_mpp,
        )


def _collect_fast_decision_models_kev_mlx(ctx: _CollectorCtx) -> None:
    from fast_decision_models import kev_mlx as km

    # Pre-import `fast_shared.gdn_kernels` OUTSIDE the capture monkeypatch so its
    # module-level kernels are initialized normally instead of triggering `stop_after=1`
    # before `_build_qwen35_backbone` reaches `kev_gated_delta_step_packed_btree`.
    km._get_gdn_kernels_mod()

    ctx.capture_one(
        "kev_gated_delta_step_packed_btree",
        km,
        lambda: km._build_qwen35_backbone({}, {}),
        hot_path="Kev-0.8B packed B-tree GDN",
        t_metal="bfloat16_t",
        template_defs={
            "InT": "bfloat16_t",
            "StT": "float",
            "Hv": "16",
            "Hk": "8",
            "Dk": "128",
            "Dv": "128",
            "WriteState": "true",
        },
        buf_overrides={
            "q": "const device bfloat16_t*",
            "k": "const device bfloat16_t*",
            "v": "const device bfloat16_t*",
            "g": "const device float*",
            "beta": "const device bfloat16_t*",
            "state_in": "const device float*",
            "owner_idx": "const device int*",
            "T": "const constant int&",
            "y": "device bfloat16_t*",
            "acc_f32": "device float*",
        },
        stop_after=1,
        expected_name="kev_gated_delta_step_packed_btree",
    )


ModuleCollector = Callable[[_CollectorCtx], None]

# Canonical mapping of every Metal kernel module across packages/*/src/ -> (package_name, collector)
MODULE_COLLECTORS: dict[str, tuple[str, ModuleCollector]] = {
    "fast_bge_small.gpu": ("fast-bge-small", _collect_fast_bge_small_gpu),
    "fast_decision_models.kev_mlx": ("fast-decision-models", _collect_fast_decision_models_kev_mlx),
    "fast_embeddinggemma_2.gpu": ("fast-embeddinggemma-2", _collect_fast_embeddinggemma_2_gpu),
    "fast_gemma4.block_isolated": ("fast-gemma4", _collect_fast_gemma4_block_isolated),
    "fast_gemma4.kernels": ("fast-gemma4", _collect_fast_gemma4_kernels),
    "fast_gpt_oss.kernels": ("fast-gpt-oss", _collect_fast_gpt_oss_kernels),
    "fast_pplx.gpu": ("fast-pplx", _collect_fast_pplx_gpu),
    "fast_qwen3.rolling": ("fast-qwen3", _collect_fast_qwen3_rolling),
    "fast_qwen4._decode_kernels": ("fast-qwen4", _collect_fast_qwen4_decode_kernels),
    "fast_qwen4._head": ("fast-qwen4", _collect_fast_qwen4_head),
    "fast_qwen4._qsa_indexer_metal": ("fast-qwen4", _collect_fast_qwen4_qsa_indexer_metal),
    "fast_qwen4._qsa_prefill": ("fast-qwen4", _collect_fast_qwen4_qsa_prefill),
    "fast_qwen4.ple": ("fast-qwen4", _collect_fast_qwen4_ple),
    "fast_qwen4.qsa": ("fast-qwen4", _collect_fast_qwen4_qsa),
    "fast_shared._kv_decode_metal": ("fast-shared", _collect_fast_shared_kv_decode_metal),
    "fast_shared.argmax": ("fast-shared", _collect_fast_shared_argmax),
    "fast_shared.e8_lattice": ("fast-shared", _collect_fast_shared_e8_lattice),
    "fast_shared.exact_linear_kernels": ("fast-shared", _collect_fast_shared_exact_linear_kernels),
    "fast_shared.gdn_kernels": ("fast-shared", _collect_fast_shared_gdn_kernels),
    "fast_shared.kv_quant": ("fast-shared", _collect_fast_shared_kv_quant),
    "fast_shared.kv_sketch": ("fast-shared", _collect_fast_shared_kv_sketch),
    "fast_shared.l5_d8": ("fast-shared", _collect_fast_shared_l5_d8),
    "fast_shared.l5_metal": ("fast-shared", _collect_fast_shared_l5_metal),
    "fast_shared.metal_mpp": ("fast-shared", _collect_fast_shared_metal_mpp),
    "fast_shared.metal_mpp_bf16": ("fast-shared", _collect_fast_shared_metal_mpp_bf16),
    "fast_shared.metal_mpp_int8": ("fast-shared", _collect_fast_shared_metal_mpp_int8),
    "fast_shared.moe_xort_mixed_metal": ("fast-shared", _collect_fast_shared_moe_xort_mixed_metal),
    "fast_shared.moe_qmv_metal": ("fast-shared", _collect_fast_shared_moe_qmv_metal),
    "fast_shared.moe_router_metal": ("fast-shared", _collect_fast_shared_moe_router_metal),
    "fast_shared.qsa_indexer_32b": ("fast-shared", _collect_fast_shared_qsa_indexer_32b),
    "fast_shared.roofline": ("fast-shared", _collect_fast_shared_roofline),
    "fast_shared.subspace_adapter": ("fast-shared", _collect_fast_shared_subspace_adapter),
    "fast_shared.topk_metal": ("fast-shared", _collect_fast_shared_topk_metal),
    "fast_shared.vpack_compressed": ("fast-shared", _collect_fast_shared_vpack_compressed),
    "fast_shared.weighted_cvp": ("fast-shared", _collect_fast_shared_weighted_cvp),
    "fast_shared.xor_trellis_metal": ("fast-shared", _collect_fast_shared_xor_trellis_metal),
}

REGISTERED_MODULES: frozenset[str] = frozenset(MODULE_COLLECTORS.keys())


def collect_repo_kernels(
    repo_root: Path,
    *,
    packages: Sequence[str] | None = None,
    modules: Sequence[str] | None = None,
) -> list[KernelAuditSpec]:
    """Collect ``KernelAuditSpec`` entries from registered repo modules (lazy MLX import)."""
    _ensure_repo_src_on_path(repo_root)
    pkg_filter = set(packages) if packages else None
    mod_filter = set(modules) if modules else None

    specs: list[KernelAuditSpec] = []
    seen_global: set[str] = set()
    try:
        for mod_name in sorted(MODULE_COLLECTORS.keys()):
            pkg_name, collector = MODULE_COLLECTORS[mod_name]
            if pkg_filter is not None and pkg_name not in pkg_filter:
                continue
            if mod_filter is not None and mod_name not in mod_filter:
                continue
            ctx = _CollectorCtx(repo_root, pkg_name, mod_name)
            try:
                collector(ctx)
            except Exception as exc:
                ctx.specs.append(
                    KernelAuditSpec(
                        key=f"{mod_name}::collector_error",
                        package=pkg_name,
                        module=mod_name,
                        label="collector_error",
                        capture_error=f"collector failed: {exc}",
                    )
                )
            for sp in ctx.specs:
                if sp.key in seen_global:
                    raise ValueError(f"Duplicate kernel audit key across repo collection: {sp.key}")
                seen_global.add(sp.key)
            specs.extend(ctx.specs)
    finally:
        _scrub_sys_modules_stubs()
    return specs


# ---------------------------------------------------------------------------
# Shrink-Only Baseline Ratchet & Reporting
# ---------------------------------------------------------------------------

def _parse_baseline_entry(raw: Any) -> tuple[int, bool]:
    """Return ``(max_spill_bytes, allow_const_device_violation)`` for a baseline entry."""
    if raw is None:
        return 0, False
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(raw), False
    if isinstance(raw, Mapping):
        return int(raw.get("spill_bytes", 0)), bool(raw.get("const_device_violation", False))
    raise ValueError(f"Unsupported baseline entry format: {raw!r}")


def _extract_arch_kernels(baseline: Mapping[str, Any] | None, gpu_generation: str) -> dict[str, Any] | None:
    if baseline is None or not isinstance(baseline, Mapping) or not baseline:
        return None
    if "architectures" in baseline:
        archs = baseline["architectures"]
        if not isinstance(archs, Mapping):
            return None
        arch_sec = archs.get(gpu_generation)
        if not isinstance(arch_sec, Mapping):
            return None
        kernels = arch_sec.get("kernels")
        if not isinstance(kernels, Mapping):
            return None
        return dict(kernels)
    if "schema_version" in baseline:
        return None
    # Support flat ``{"apple9": {...}}`` or direct ``{key: spill_bytes}`` in unit tests
    arch_keys = set(_GPU_GEN_ORDER.keys()) | {"unknown"}
    if any(k in arch_keys for k in baseline):
        if gpu_generation not in baseline:
            return None
        sub = baseline[gpu_generation]
        if not isinstance(sub, Mapping):
            return None
        if "kernels" in sub:
            return dict(sub["kernels"]) if isinstance(sub["kernels"], Mapping) else None
        return dict(sub)
    return dict(baseline)


def evaluate_ratchet(
    results: Sequence[KernelAuditResult],
    *,
    mode: Literal["strict", "baseline"] = "strict",
    baseline: Mapping[str, Any] | None = None,
    gpu_generation: str = "apple9",
    unregistered_modules: Sequence[str] = (),
) -> RatchetVerdict:
    """Evaluate audit results under ``strict`` (0 B everywhere) or ``baseline`` (shrink-only ratchet)."""
    failures: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    legacy_spills: list[dict[str, Any]] = []

    unreg = sorted(unregistered_modules)
    for mod in unreg:
        failures.append({"kind": "unregistered_module", "module": mod, "detail": "missing from spill_guard registry"})

    arch_baseline: dict[str, Any] | None = None
    if mode == "baseline":
        arch_baseline = _extract_arch_kernels(baseline, gpu_generation)
        if arch_baseline is None:
            failures.append({
                "kind": "missing_architecture_baseline",
                "gpu_generation": gpu_generation,
                "detail": f"No baseline entry found for architecture '{gpu_generation}'; run --update-baseline on this chip.",
            })
            arch_baseline = {}

    total_audited = 0
    zero_spill = 0
    spilling = 0
    skipped = 0
    compile_errors = 0
    const_violations = 0

    seen_result_keys: set[str] = set()
    for res in results:
        if res.key in seen_result_keys:
            failures.append({
                "kind": "duplicate_key",
                "key": res.key,
                "module": res.module,
                "detail": f"Duplicate audit result key detected: {res.key}",
            })
        seen_result_keys.add(res.key)
        if res.status == "skipped":
            skipped += 1
            continue
        total_audited += 1
        if not res.compile_ok or res.status != "ok" or res.spill_bytes is None:
            compile_errors += 1
            failures.append({
                "kind": res.status,
                "key": res.key,
                "module": res.module,
                "error": res.compile_error or "compilation or Mach-O parse failed",
            })
            continue

        sp = int(res.spill_bytes)
        if sp == 0:
            zero_spill += 1
        else:
            spilling += 1
        if res.const_device_violation:
            const_violations += 1

        if mode == "strict":
            if sp > 0:
                failures.append({
                    "kind": "spill",
                    "key": res.key,
                    "module": res.module,
                    "spill_bytes": sp,
                    "baseline_spill_bytes": 0,
                })
            if res.const_device_violation:
                failures.append({
                    "kind": "const_device_violation",
                    "key": res.key,
                    "module": res.module,
                    "error": res.const_device_error or "const device input address-space error",
                })
        else:
            assert arch_baseline is not None
            base_spill, base_const_ok = _parse_baseline_entry(arch_baseline.get(res.key))
            if sp > base_spill:
                failures.append({
                    "kind": "spill_regression",
                    "key": res.key,
                    "module": res.module,
                    "spill_bytes": sp,
                    "baseline_spill_bytes": base_spill,
                    "delta_bytes": sp - base_spill,
                })
            elif sp < base_spill:
                improvements.append({
                    "kind": "spill_improved",
                    "key": res.key,
                    "module": res.module,
                    "old_spill_bytes": base_spill,
                    "new_spill_bytes": sp,
                    "saved_bytes": base_spill - sp,
                })
            if res.const_device_violation and not base_const_ok:
                failures.append({
                    "kind": "const_device_violation",
                    "key": res.key,
                    "module": res.module,
                    "error": res.const_device_error or "const device input address-space error",
                })
            elif (not res.const_device_violation) and base_const_ok:
                improvements.append({
                    "kind": "const_device_fixed",
                    "key": res.key,
                    "module": res.module,
                })

            if 0 < sp <= base_spill:
                legacy_spills.append({
                    "key": res.key,
                    "module": res.module,
                    "package": res.package,
                    "spill_bytes": sp,
                    "tg_sram_bytes": res.tg_sram_bytes,
                    "max_threads": res.max_threads,
                    "hot_path": res.hot_path,
                })

    legacy_spills.sort(key=lambda r: (-int(r["spill_bytes"]), r["key"]))
    return RatchetVerdict(
        passed=len(failures) == 0,
        mode=mode,
        gpu_generation=gpu_generation,
        total_audited=total_audited,
        zero_spill_count=zero_spill,
        spilling_count=spilling,
        skipped_count=skipped,
        compile_error_count=compile_errors,
        const_device_violation_count=const_violations,
        unregistered_modules=unreg,
        failures=failures,
        improvements=improvements,
        legacy_spills=legacy_spills,
    )


def check_baseline_update_monotonicity(
    results: Sequence[KernelAuditResult],
    *,
    gpu_generation: str,
    existing_baseline: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return any violations that would loosen an existing architecture's baseline ratchet.

    When ``existing_baseline`` does not yet contain a section for ``gpu_generation`` (e.g.,
    creating a brand-new baseline file or recording a brand-new architecture such as
    ``apple10`` alongside ``apple9``), returns ``[]`` so first-time capture succeeds cleanly.
    When an architecture section already exists, ANY increase in ``spill_bytes`` (including a
    brand-new kernel with ``spill_bytes > 0``), ANY ``const_device_violation`` regression
    (``False -> True`` or brand-new kernel with ``const_device_violation=True``), or ANY
    compile/capture/parse error is reported as a violation.
    """
    violations: list[dict[str, Any]] = []
    if existing_baseline is None or not isinstance(existing_baseline, Mapping) or not existing_baseline:
        return violations

    existing_arch_kernels: dict[str, Any] | None = None
    if "architectures" in existing_baseline:
        archs = existing_baseline["architectures"]
        if not isinstance(archs, Mapping):
            raise ValueError("Existing baseline JSON has malformed non-mapping 'architectures' field.")
        if gpu_generation not in archs:
            return violations
        arch_sec = archs[gpu_generation]
        if not isinstance(arch_sec, Mapping) or not isinstance(arch_sec.get("kernels"), Mapping):
            raise ValueError(
                f"Existing baseline JSON has malformed '{gpu_generation}' architecture section."
            )
        existing_arch_kernels = dict(arch_sec["kernels"])
    else:
        existing_arch_kernels = _extract_arch_kernels(existing_baseline, gpu_generation)
        if existing_arch_kernels is None:
            return violations

    for res in results:
        if res.status == "skipped":
            continue
        if not res.compile_ok or res.status != "ok" or res.spill_bytes is None:
            violations.append({
                "kind": res.status,
                "key": res.key,
                "module": res.module,
                "error": res.compile_error or "compilation or Mach-O parse failed",
            })
            continue
        is_existing_entry = res.key in existing_arch_kernels
        old_spill, old_const = _parse_baseline_entry(existing_arch_kernels.get(res.key))
        new_spill = int(res.spill_bytes)
        if new_spill > old_spill:
            violations.append({
                "kind": "spill_loosen" if is_existing_entry else "new_spilling_kernel",
                "key": res.key,
                "module": res.module,
                "old_spill_bytes": old_spill,
                "new_spill_bytes": new_spill,
                "delta_bytes": new_spill - old_spill,
            })
        if res.const_device_violation and not old_const:
            violations.append({
                "kind": "const_device_loosen" if is_existing_entry else "new_const_device_violation",
                "key": res.key,
                "module": res.module,
                "old_const_device_violation": False,
                "new_const_device_violation": True,
                "error": res.const_device_error or "const device input address-space error",
            })
    return violations


def build_baseline_document(
    results: Sequence[KernelAuditResult],
    *,
    host_info: HostMetalInfo,
    existing_baseline: Mapping[str, Any] | None = None,
    allow_loosen: bool = False,
    loosen_reason: str | None = None,
) -> dict[str, Any]:
    """Construct a multi-architecture shrink-only baseline JSON document.

    Only non-zero spills and legacy ``const_device_violation`` entries are stored explicitly;
    omitted kernels implicitly carry a strict ``0 B`` / ``const_device_violation=false`` budget.
    Preserves other GPU generations already present in ``existing_baseline``.

    Enforces strict downward monotonicity whenever ``host_info.gpu_generation`` is already
    present in ``existing_baseline``: raises ``BaselineLoosenError`` unless ``allow_loosen=True``
    is passed with a non-empty ``loosen_reason``. Always fails closed on compile/parse errors
    or duplicate keys.
    """
    seen_keys: set[str] = set()
    for res in results:
        if res.key in seen_keys:
            raise ValueError(f"Duplicate kernel audit key in baseline results: {res.key}")
        seen_keys.add(res.key)
        if res.status not in ("ok", "skipped") or (res.status == "ok" and (not res.compile_ok or res.spill_bytes is None)):
            raise ValueError(
                f"Cannot build baseline with compile/capture/parse error in {res.key}: {res.compile_error or res.status}"
            )

    clean_reason = str(loosen_reason).strip() if loosen_reason is not None else ""
    if allow_loosen and not clean_reason:
        raise ValueError("allow_loosen=True requires a non-empty loosen_reason justification.")

    loosen_violations = check_baseline_update_monotonicity(
        results,
        gpu_generation=host_info.gpu_generation,
        existing_baseline=existing_baseline,
    )
    if loosen_violations and not allow_loosen:
        raise BaselineLoosenError(loosen_violations, gpu_generation=host_info.gpu_generation)

    architectures: dict[str, Any] = {}
    if isinstance(existing_baseline, Mapping) and isinstance(existing_baseline.get("architectures"), Mapping):
        for arch_k, arch_v in existing_baseline["architectures"].items():
            architectures[str(arch_k)] = copy.deepcopy(arch_v)

    ok_res = [r for r in results if r.status == "ok" and r.compile_ok and r.spill_bytes is not None]
    skipped = sum(1 for r in results if r.status == "skipped")
    zero_spill = sum(1 for r in ok_res if r.spill_bytes == 0)
    spilling = sum(1 for r in ok_res if (r.spill_bytes or 0) > 0)
    const_viols = sum(1 for r in ok_res if r.const_device_violation)

    kernels_map: dict[str, dict[str, Any]] = {}
    for res in sorted(ok_res, key=lambda r: (-(r.spill_bytes or 0), r.key)):
        sp = int(res.spill_bytes or 0)
        if sp > 0 or res.const_device_violation:
            entry: dict[str, Any] = {"spill_bytes": sp}
            if res.const_device_violation:
                entry["const_device_violation"] = True
            kernels_map[res.key] = entry

    arch_metadata: dict[str, Any] = {
        "device_name": host_info.device_name,
        "macos_version": host_info.macos_version,
        "supports_metal4": host_info.supports_metal4,
        "supports_apple10_nax": host_info.supports_apple10_nax,
        "total_audited": len(ok_res),
        "zero_spill_count": zero_spill,
        "spilling_count": spilling,
        "skipped_count": skipped,
        "const_device_violation_count": const_viols,
    }
    if loosen_violations and allow_loosen:
        arch_metadata["last_loosen_reason"] = clean_reason
        arch_metadata["last_loosened_kernels"] = sorted({str(v["key"]) for v in loosen_violations})

    architectures[host_info.gpu_generation] = {
        "metadata": arch_metadata,
        "kernels": kernels_map,
    }
    ordered_architectures = {
        k: architectures[k]
        for k in sorted(architectures.keys(), key=lambda ak: (_GPU_GEN_ORDER.get(ak, 999), ak))
    }

    return {
        "schema_version": 1,
        "description": (
            "Shrink-only Apple Silicon AGX Mach-O Field-14 stack-spill and const-device ratchet baseline. "
            "Kernels absent from `kernels` have an implicit 0 B / zero const-device budget."
        ),
        "architectures": ordered_architectures,
    }


def load_baseline(path: Path) -> dict[str, Any]:
    """Load a spill-guard baseline JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def format_audit_report(
    results: Sequence[KernelAuditResult],
    verdict: RatchetVerdict,
    *,
    host_info: HostMetalInfo,
    elapsed_sec: float | None = None,
    verbose: bool = False,
) -> str:
    """Format a crisp human-readable spill-guard summary, burn-down list, and failures."""
    lines: list[str] = []
    timing = f" in {elapsed_sec:.2f}s" if elapsed_sec is not None else ""
    status_tag = "PASS" if verdict.passed else "FAIL"
    lines.append(
        f"[fast-spill-guard] {status_tag} ({verdict.mode}, {host_info.device_name} / "
        f"{host_info.gpu_generation}, macOS {host_info.macos_version}){timing}"
    )
    lines.append(
        f"  Audited: {verdict.total_audited} | 0 B spill: {verdict.zero_spill_count} | "
        f">0 B spill: {verdict.spilling_count} | const_device viol: {verdict.const_device_violation_count} | "
        f"compile/parse err: {verdict.compile_error_count} | skipped: {verdict.skipped_count}"
    )

    if verdict.improvements:
        lines.append(f"\nCelebration! {len(verdict.improvements)} kernel(s) improved below baseline:")
        for imp in verdict.improvements:
            if imp["kind"] == "spill_improved":
                lines.append(
                    f"  IMPROVED: {imp['key']}: {imp['old_spill_bytes']} B -> {imp['new_spill_bytes']} B "
                    f"(-{imp['saved_bytes']} B)! Run --update-baseline to lock in the ratchet."
                )
            else:
                lines.append(
                    f"  FIXED:    {imp['key']}: const_device_violation resolved! Run --update-baseline to lock in."
                )

    if verdict.legacy_spills:
        lines.append(f"\nBurn-Down List (>0 B legacy spills within baseline: {len(verdict.legacy_spills)}):")
        lines.append(f"  {'Key':64s} | {'Spill(B)':>8s} | {'TG(B)':>7s} | {'MaxT':>4s}")
        lines.append("  " + "-" * 92)
        for row in verdict.legacy_spills:
            lines.append(
                f"  {row['key']:64s} | {row['spill_bytes']:8d} | "
                f"{str(row['tg_sram_bytes']):>7s} | {str(row['max_threads']):>4s}"
            )

    if verdict.failures:
        lines.append(f"\nFailures ({len(verdict.failures)}):")
        for fail in verdict.failures:
            kind = fail["kind"]
            if kind in ("spill", "spill_regression"):
                lines.append(
                    f"  FAIL [{kind}] {fail['key']}: {fail['spill_bytes']} B > baseline {fail['baseline_spill_bytes']} B"
                )
            elif kind == "const_device_violation":
                lines.append(f"  FAIL [const_device] {fail['key']}: {fail.get('error', '')}")
            elif kind == "unregistered_module":
                lines.append(f"  FAIL [unregistered_module] {fail['module']}: {fail.get('detail', '')}")
            else:
                lines.append(f"  FAIL [{kind}] {fail.get('key', fail.get('gpu_generation', ''))}: {fail.get('error', fail.get('detail', ''))}")

    if verbose:
        ok_sorted = sorted(
            [r for r in results if r.status == "ok"],
            key=lambda r: (-(r.spill_bytes or 0), r.key),
        )
        lines.append(f"\nAll Audited Kernels ({len(ok_sorted)}):")
        lines.append(f"  {'Key':64s} | {'Spill(B)':>8s} | {'TG(B)':>7s} | {'MaxT':>4s} | {'ConstDev':>8s}")
        lines.append("  " + "-" * 104)
        for r in ok_sorted:
            cd = "VIOL" if r.const_device_violation else "ok"
            lines.append(
                f"  {r.key:64s} | {str(r.spill_bytes):>8s} | {str(r.tg_sram_bytes):>7s} | "
                f"{str(r.max_threads):>4s} | {cd:>8s}"
            )

    return "\n".join(lines)


__all__ = [
    "AgxBinaryMetadata",
    "BaselineLoosenError",
    "HostMetalInfo",
    "KernelAuditResult",
    "KernelAuditSpec",
    "MODULE_COLLECTORS",
    "REGISTERED_MODULES",
    "RatchetVerdict",
    "SYNTHETIC_SPILL_1K_MSL",
    "SYNTHETIC_ZERO_SPILL_MSL",
    "audit_kernel_spec",
    "audit_kernel_specs",
    "build_baseline_document",
    "build_standalone_msl",
    "check_baseline_update_monotonicity",
    "check_registry_coverage",
    "collect_repo_kernels",
    "compile_and_inspect_msl",
    "detect_host_metal_info",
    "discover_metal_kernel_modules",
    "evaluate_ratchet",
    "find_captured_stub_leaks",
    "format_audit_report",
    "is_metal_compiler_available",
    "load_baseline",
    "parse_agx_binary_metadata",
]
