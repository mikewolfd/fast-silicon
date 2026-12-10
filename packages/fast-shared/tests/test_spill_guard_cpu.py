"""Pure-CPU tests for ``fast-spill-guard`` (Mach-O Field-14 spill parser, const-device guard, ratchet, AST check)."""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

import pytest

from fast_shared import spill_guard as sg


REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_PATH = REPO_ROOT / "configs" / "metal_spill_baseline.json"
CLI_SCRIPT = REPO_ROOT / "scripts" / "spill_guard.py"

_REQUIRES_METAL = pytest.mark.skipif(
    not sg.is_metal_compiler_available(),
    reason="macOS Metal.framework CPU compiler unavailable",
)


def _make_result(
    key: str,
    *,
    spill_bytes: int | None = 0,
    const_device_violation: bool = False,
    compile_ok: bool = True,
    status: str = "ok",
    compile_error: str | None = None,
) -> sg.KernelAuditResult:
    mod = key.split("::", 1)[0] if "::" in key else "test_mod"
    lbl = key.split("::", 1)[1] if "::" in key else key
    return sg.KernelAuditResult(
        key=key,
        package="fast-shared",
        module=mod,
        label=lbl,
        status=status,
        compile_ok=compile_ok,
        spill_bytes=spill_bytes,
        tg_sram_bytes=0 if compile_ok else None,
        max_threads=1024 if compile_ok else None,
        thread_execution_width=32 if compile_ok else None,
        text_bytes=256 if compile_ok else None,
        const_device_violation=const_device_violation,
        const_device_error="const constant mismatch" if const_device_violation else None,
        compile_error=compile_error,
    )


def _build_synthetic_fb(
    *,
    spill_bytes: int | None,
    truncate_vtable: bool = False,
    odd_vtable_sz: bool = False,
    truncate_field14: bool = False,
) -> bytes:
    """Construct a minimal FlatBuffer matching Apple AGX ``__GPU_METADATA,__compute`` layout."""
    # Layout:
    #   [0..4]   u32 root_pos = 16
    #   [4..12]  root vtable (vt_sz=6, obj_sz=8, f0_off=4)
    #   [12..16] padding
    #   [16..24] root table: i32 vt_rel=12 (16-12=4), u32 f0_uoff=44 (inner_pos = 20 + 44 = 64)
    #   [24..60] inner vtable (16 fields -> vt_sz = 4 + 32 = 36): f0=4, f14=8 (or 0 if omitted)
    #   [60..64] padding
    #   [64..76] inner table: i32 vt_rel=40 (64-40=24), u32 f0=1, u32 f14=spill_bytes
    buf = bytearray(80)
    struct.pack_into("<I", buf, 0, 16)
    struct.pack_into("<HHH", buf, 4, 6, 8, 4)
    struct.pack_into("<iI", buf, 16, 12, 44)

    inner_vt_sz = 37 if odd_vtable_sz else 36
    inner_obj_sz = 10 if truncate_field14 else 12
    struct.pack_into("<HH", buf, 24, inner_vt_sz, inner_obj_sz)
    struct.pack_into("<H", buf, 24 + 4 + 2 * 0, 4)  # field 0 present at +4
    if spill_bytes is not None:
        struct.pack_into("<H", buf, 24 + 4 + 2 * 14, 8)  # field 14 at +8
    struct.pack_into("<iII", buf, 64, 40, 1, int(spill_bytes or 0))
    if truncate_vtable:
        # Claim vtable size exceeds FlatBuffer length
        struct.pack_into("<H", buf, 24, 120)
    return bytes(buf)


def _build_synthetic_macho(
    fb_payload: bytes,
    *,
    sect_size_override: int | None = None,
    sect_off_override: int | None = None,
    nsects_override: int | None = None,
    sizeofcmds_override: int | None = None,
    num_sections: int = 1,
    compute_section_index: int = 0,
) -> bytes:
    """Wrap ``fb_payload`` inside a valid 64-bit Mach-O with ``__GPU_METADATA,__compute``."""
    cmdsize = 72 + num_sections * 80  # LC_SEGMENT_64 header + N section_64 entries
    sizeofcmds = cmdsize if sizeofcmds_override is None else sizeofcmds_override
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 0x1, 1, sizeofcmds, 0, 0)
    seg_hdr = bytearray(72)
    struct.pack_into("<II", seg_hdr, 0, 0x19, cmdsize)
    seg_hdr[8:22] = b"__GPU_METADATA"
    struct.pack_into("<I", seg_hdr, 64, num_sections if nsects_override is None else nsects_override)

    data_off = 32 + cmdsize
    s_off = data_off if sect_off_override is None else sect_off_override
    s_size = len(fb_payload) if sect_size_override is None else sect_size_override
    sects = bytearray()
    for idx in range(num_sections):
        sect = bytearray(80)
        if idx == compute_section_index:
            sect[0:9] = b"__compute"
            sect[16:30] = b"__GPU_METADATA"
            struct.pack_into("<QQI", sect, 32, 0, s_size, s_off)
        else:
            sect[0:5] = b"__pad"
            sect[16:22] = b"__DATA"
            struct.pack_into("<QQI", sect, 32, 0, 0, data_off)
        sects.extend(sect)
    return hdr + bytes(seg_hdr) + bytes(sects) + fb_payload


def test_zero_eager_mlx_import_on_module_and_compiler() -> None:
    """Importing ``fast_shared.spill_guard`` and compiling raw MSL must NEVER eagerly import ``mlx``."""
    src_dir = str(REPO_ROOT / "packages" / "fast-shared" / "src")
    code = (
        "import sys; "
        "import fast_shared.spill_guard as sg; "
        "info = sg.detect_host_metal_info(); "
        "res = sg.compile_and_inspect_msl(sg.SYNTHETIC_ZERO_SPILL_MSL, 'ctrl_zero_spill') if info.available else None; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, "
        "[m for m in sys.modules if m.startswith('mlx')]; "
        "assert res is None or (res.compile_ok and res.spill_bytes == 0)"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_parse_agx_binary_metadata_fail_closed_and_multi_slice() -> None:
    """Verify strict FlatBuffer/Mach-O bounds, fail-closed corruption handling, and max-spill slice tracking."""
    # Empty bytes & invalid bytes -> fail closed (P2-4)
    meta_empty = sg.parse_agx_binary_metadata(b"")
    assert meta_empty.stack_spill_bytes is None
    assert meta_empty.macho_count == 0
    assert meta_empty.text_bytes is None

    meta_bad = sg.parse_agx_binary_metadata(b"not-a-valid-macho-archive")
    assert meta_bad.stack_spill_bytes is None
    assert meta_bad.macho_count == 0
    assert meta_bad.text_bytes is None

    # Valid 0 B (field 14 omitted) and valid 128 B
    m0 = sg.parse_agx_binary_metadata(_build_synthetic_macho(_build_synthetic_fb(spill_bytes=None)))
    assert m0.stack_spill_bytes == 0 and m0.macho_count == 1
    m128 = sg.parse_agx_binary_metadata(_build_synthetic_macho(_build_synthetic_fb(spill_bytes=128)))
    assert m128.stack_spill_bytes == 128 and m128.inner_fields.get(14) == 128

    # P2-4: Valid segment with nsects > 64 (nsects=70, __compute at index 68) must not truncate
    m_many_sects = sg.parse_agx_binary_metadata(
        _build_synthetic_macho(
            _build_synthetic_fb(spill_bytes=192),
            num_sections=70,
            compute_section_index=68,
        )
    )
    assert m_many_sects.stack_spill_bytes == 192
    assert m_many_sects.inner_fields.get(14) == 192
    assert m_many_sects.macho_count == 1

    # P2-5: Multi-slice archive keeps inner_fields from the MAX-spill slice (256 B > 64 B)
    s_hi = _build_synthetic_macho(_build_synthetic_fb(spill_bytes=256))
    s_lo = _build_synthetic_macho(_build_synthetic_fb(spill_bytes=64))
    m_multi = sg.parse_agx_binary_metadata(s_hi + b"\x00" * 16 + s_lo)
    assert m_multi.stack_spill_bytes == 256
    assert m_multi.inner_fields.get(14) == 256
    assert m_multi.macho_count == 2

    # P0-1: Truncated section / small section / s_off < 32 -> fail closed (None)
    assert sg.parse_agx_binary_metadata(
        _build_synthetic_macho(_build_synthetic_fb(spill_bytes=0), sect_size_override=8)
    ).stack_spill_bytes is None
    assert sg.parse_agx_binary_metadata(
        _build_synthetic_macho(_build_synthetic_fb(spill_bytes=0), sect_size_override=9999)
    ).stack_spill_bytes is None
    assert sg.parse_agx_binary_metadata(
        _build_synthetic_macho(_build_synthetic_fb(spill_bytes=0), sect_off_override=16)
    ).stack_spill_bytes is None

    # P0-1: Truncated vtable / odd vt_sz / truncated field 14 -> fail closed (None)
    assert sg.parse_agx_binary_metadata(
        _build_synthetic_macho(_build_synthetic_fb(spill_bytes=0, truncate_vtable=True))
    ).stack_spill_bytes is None
    assert sg.parse_agx_binary_metadata(
        _build_synthetic_macho(_build_synthetic_fb(spill_bytes=0, odd_vtable_sz=True))
    ).stack_spill_bytes is None
    assert sg.parse_agx_binary_metadata(
        _build_synthetic_macho(_build_synthetic_fb(spill_bytes=128, truncate_field14=True))
    ).stack_spill_bytes is None

    # P0-1: Corrupt 2nd slice after valid 1st slice must fail the ENTIRE archive closed
    corrupt_slice = _build_synthetic_macho(_build_synthetic_fb(spill_bytes=128, truncate_field14=True))
    assert sg.parse_agx_binary_metadata(s_lo + b"\x00" * 16 + corrupt_slice).stack_spill_bytes is None

    # P1-6: Malformed LC_SEGMENT_64 (72 + nsects * 80 > cmdsize or cmd exceeding sizeofcmds) rejected
    assert sg.parse_agx_binary_metadata(
        _build_synthetic_macho(_build_synthetic_fb(spill_bytes=0), nsects_override=5)
    ).stack_spill_bytes is None
    assert sg.parse_agx_binary_metadata(
        _build_synthetic_macho(_build_synthetic_fb(spill_bytes=0), sizeofcmds_override=64)
    ).stack_spill_bytes is None


@_REQUIRES_METAL
def test_macho_field14_synthetic_zero_and_spilling_kernels() -> None:
    """Verify exact Mach-O Field-14 spill bytes and TG-SRAM bytes on synthetic 0-spill & spilling kernels."""
    # 1. Trivial 0-spill vector add kernel
    zero_spec = sg.KernelAuditSpec(
        key="synthetic::zero_spill_vec_add",
        package="synthetic",
        module="synthetic",
        label="zero_spill_vec_add",
        input_names=("a", "b"),
        output_names=("out",),
        t_metal="float",
        source=(
            "uint tid = thread_position_in_grid.x;\n"
            "out[tid] = a[tid] + b[tid];\n"
        ),
    )
    res_zero = sg.audit_kernel_spec(zero_spec)
    assert res_zero.status == "ok", res_zero.compile_error
    assert res_zero.compile_ok is True
    assert res_zero.spill_bytes == 0
    assert res_zero.tg_sram_bytes == 0
    assert res_zero.max_threads is not None and res_zero.max_threads > 0
    assert res_zero.text_bytes is not None and res_zero.text_bytes > 0
    assert res_zero.const_device_violation is False

    # 2. Deliberate stack-spilling kernel: dynamically-indexed float arr[128] (>= 512 B)
    spill_128_spec = sg.KernelAuditSpec(
        key="synthetic::spill_arr128",
        package="synthetic",
        module="synthetic",
        label="spill_arr128",
        input_names=("a", "idx"),
        output_names=("out",),
        t_metal="float",
        buf_overrides={"a": "const device float*", "idx": "const device int*", "out": "device float*"},
        source=(
            "uint tid = thread_position_in_grid.x;\n"
            "float arr[128];\n"
            "for (int i = 0; i < 128; ++i) arr[i] = a[tid + i] * float(i + 1);\n"
            "int k = idx[tid] & 127;\n"
            "float acc = 0.0f;\n"
            "for (int i = 0; i < 64; ++i) acc += arr[(k + i * 5) & 127];\n"
            "out[tid] = acc;\n"
        ),
    )
    res_128 = sg.audit_kernel_spec(spill_128_spec)
    assert res_128.status == "ok", res_128.compile_error
    assert res_128.compile_ok is True
    assert res_128.spill_bytes is not None and res_128.spill_bytes >= 512
    assert res_128.spill_bytes % 16 == 0
    assert res_128.const_device_violation is False

    # 3. Calibrated 1 KiB positive control (float buf[256] -> 1040 B on Apple9)
    res_1k = sg.compile_and_inspect_msl(sg.SYNTHETIC_SPILL_1K_MSL, "ctrl_spill_1k")
    assert res_1k.status == "ok", res_1k.compile_error
    assert res_1k.spill_bytes is not None and res_1k.spill_bytes >= 1024
    assert res_1k.spill_bytes > res_128.spill_bytes

    # 4. Threadgroup SRAM extraction (threadgroup float sh[256] == 1024 B, 0 B spill)
    tg_spec = sg.KernelAuditSpec(
        key="synthetic::tg_sram_1k",
        package="synthetic",
        module="synthetic",
        label="tg_sram_1k",
        input_names=("a",),
        output_names=("out",),
        t_metal="float",
        source=(
            "threadgroup float sh[256];\n"
            "uint lid = thread_index_in_threadgroup;\n"
            "uint gid = thread_position_in_grid.x;\n"
            "sh[lid] = a[gid];\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "out[gid] = sh[255u - lid];\n"
        ),
    )
    res_tg = sg.audit_kernel_spec(tg_spec)
    assert res_tg.status == "ok", res_tg.compile_error
    assert res_tg.spill_bytes == 0
    assert res_tg.tg_sram_bytes == 1024
    assert res_tg.const_device_violation is False


def test_raw_msl_signature_rewrite_and_device_const_qualifier() -> None:
    """Balanced-paren rewrite must convert ``buffer(1)+`` and ``device const`` without mangling (P1-1, P2-2)."""
    assert sg._apply_address_space("device const float*", is_out=False, input_address_space="constant") == "const constant float*"
    assert sg._apply_address_space("const device float*", is_out=False, input_address_space="constant") == "const constant float*"
    assert sg._apply_address_space("device float*", is_out=True, input_address_space="constant") == "device float*"

    raw = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void k_multi(\n"
        "    const device float* a [[buffer(0)]],\n"
        "    device const float* b [[buffer(1)]], // comment ) inside sig\n"
        "    device float* out [[buffer(2)]],\n"
        "    uint tid [[thread_position_in_grid]]\n"
        ") {\n"
        "    const device float* pb = b;\n"
        "    out[tid] = a[tid] + pb[tid];\n"
        "}\n"
    )
    rewritten = sg._rewrite_raw_msl_signature_to_constant(raw, func_name="k_multi")
    assert rewritten is not None
    assert "const constant float* a [[buffer(0)]]" in rewritten
    assert "const constant float* b [[buffer(1)]]" in rewritten
    assert "const constant const" not in rewritten
    assert "device float* out [[buffer(2)]]" in rewritten
    # Body stays untouched so Metal compiler catches `const device float* pb = b;`
    assert "const device float* pb = b;" in rewritten


@_REQUIRES_METAL
def test_const_device_constant_buffer_crash_detection_and_raw_msl_buf1() -> None:
    """Detect ``const device T*`` binding crashes on wrapped kernels AND raw MSL ``buffer(1)+``."""
    # Reproduces the exact fs-0z0j P0-1 bug: `const device T_D* p = delta + ...`
    buggy_spec = sg.KernelAuditSpec(
        key="synthetic::const_device_bug",
        package="synthetic",
        module="synthetic",
        label="const_device_bug",
        input_names=("delta", "params"),
        output_names=("out",),
        t_metal="bfloat16_t",
        template_defs={"T_D": "bfloat16_t"},
        buf_overrides={
            "delta": "const device bfloat16_t*",
            "params": "const device uint*",
            "out": "device bfloat16_t*",
        },
        source=(
            "uint tid = thread_position_in_grid.x;\n"
            "uint D = params[0];\n"
            "const device T_D* d_row = delta + size_t(tid) * D;\n"
            "out[tid] = d_row[0];\n"
        ),
    )
    res_bug = sg.audit_kernel_spec(buggy_spec)
    assert res_bug.status == "ok", res_bug.compile_error
    assert res_bug.compile_ok is True
    assert res_bug.spill_bytes == 0
    assert res_bug.const_device_violation is True
    assert res_bug.const_device_error is not None

    # Fixed version using `auto d_row = delta + ...` passes BOTH device and constant checks
    fixed_spec = sg.KernelAuditSpec(
        key="synthetic::const_device_fixed",
        package="synthetic",
        module="synthetic",
        label="const_device_fixed",
        input_names=("delta", "params"),
        output_names=("out",),
        t_metal="bfloat16_t",
        template_defs={"T_D": "bfloat16_t"},
        buf_overrides={
            "delta": "const device bfloat16_t*",
            "params": "const device uint*",
            "out": "device bfloat16_t*",
        },
        source=(
            "uint tid = thread_position_in_grid.x;\n"
            "uint D = params[0];\n"
            "auto d_row = delta + size_t(tid) * D;\n"
            "out[tid] = d_row[0];\n"
        ),
    )
    res_fix = sg.audit_kernel_spec(fixed_spec)
    assert res_fix.status == "ok", res_fix.compile_error
    assert res_fix.compile_ok is True
    assert res_fix.spill_bytes == 0
    assert res_fix.const_device_violation is False
    assert res_fix.const_device_error is None

    # Raw MSL kernel with violation strictly on buffer(1) declared as `device const` (P1-1)
    raw_buf1_spec = sg.KernelAuditSpec(
        key="synthetic::raw_buf1_const_device",
        package="synthetic",
        module="synthetic",
        label="raw_buf1_const_device",
        func_name="k_raw_buf1",
        raw_msl=(
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void k_raw_buf1(\n"
            "    const device float* a [[buffer(0)]],\n"
            "    device const float* b [[buffer(1)]],\n"
            "    device float* out [[buffer(2)]],\n"
            "    uint tid [[thread_position_in_grid]]\n"
            ") {\n"
            "    const device float* pb = b;\n"
            "    out[tid] = a[tid] + pb[tid];\n"
            "}\n"
        ),
    )
    res_raw = sg.audit_kernel_spec(raw_buf1_spec)
    assert res_raw.status == "ok", res_raw.compile_error
    assert res_raw.spill_bytes == 0
    assert res_raw.const_device_violation is True


def test_metal4_compile_guard_on_non_metal4_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Metal 4 MSL must return ``compile_error`` cleanly on hosts without Metal 4 support (P1-5)."""

    class _FakeNoMetal4Bridge:
        def host_info(self) -> sg.HostMetalInfo:
            return sg.HostMetalInfo(True, "Apple M3", "apple8", "15.5", False, False)

        def compile_to_archive(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("compile_to_archive should not be called with MTLLanguageVersion4_0")

    monkeypatch.setattr(sg, "_get_bridge", lambda: _FakeNoMetal4Bridge())
    res = sg.compile_and_inspect_msl(
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nkernel void k() {}\n",
        "k",
    )
    assert res.status == "compile_error"
    assert res.compile_ok is False
    assert res.compile_error is not None and "Metal 4" in res.compile_error


def test_ratchet_enforcement_and_fail_closed_baseline_parsing() -> None:
    """Verify strict/baseline ratchet, fail-closed ``_extract_arch_kernels``, and multi-arch ordering."""
    baseline = {
        "schema_version": 1,
        "architectures": {
            "apple9": {
                "metadata": {"device_name": "Apple M4 Pro"},
                "kernels": {
                    "m::legacy_spill": {"spill_bytes": 288},
                    "m::legacy_const": {"spill_bytes": 0, "const_device_violation": True},
                },
            }
        },
    }

    # P1-4 / P2-3: Empty/malformed schema or missing arch must return None (never silently fall through!)
    assert sg._extract_arch_kernels({}, "apple9") is None
    assert sg._extract_arch_kernels({"architectures": "corrupt"}, "apple9") is None
    assert sg._extract_arch_kernels({"architectures": {"apple9": "corrupt"}}, "apple9") is None
    assert sg._extract_arch_kernels({"architectures": {"apple9": {"metadata": {}}}}, "apple9") is None
    assert sg._extract_arch_kernels({"architectures": {"apple9": {"kernels": "bad"}}}, "apple9") is None
    assert sg._extract_arch_kernels({"schema_version": 1}, "apple9") is None
    assert sg._extract_arch_kernels({"apple9": {"m::k": 64}}, "apple10") is None
    assert sg._extract_arch_kernels({"apple9": {"m::k": 64}}, "apple9") == {"m::k": 64}

    v_empty_base = sg.evaluate_ratchet(
        [_make_result("m::clean", spill_bytes=0)],
        mode="baseline",
        baseline={},
        gpu_generation="apple9",
    )
    assert v_empty_base.passed is False
    assert any(f["kind"] == "missing_architecture_baseline" for f in v_empty_base.failures)

    # Equal to baseline -> PASS
    v_eq = sg.evaluate_ratchet(
        [
            _make_result("m::clean", spill_bytes=0),
            _make_result("m::legacy_spill", spill_bytes=288),
            _make_result("m::legacy_const", spill_bytes=0, const_device_violation=True),
        ],
        mode="baseline",
        baseline=baseline,
        gpu_generation="apple9",
    )
    assert v_eq.passed is True
    assert len(v_eq.failures) == 0
    assert len(v_eq.improvements) == 0
    assert len(v_eq.legacy_spills) == 1

    # Decreased spill & fixed const_device -> PASS + celebratory improvements
    v_imp = sg.evaluate_ratchet(
        [
            _make_result("m::clean", spill_bytes=0),
            _make_result("m::legacy_spill", spill_bytes=0),
            _make_result("m::legacy_const", spill_bytes=0, const_device_violation=False),
        ],
        mode="baseline",
        baseline=baseline,
        gpu_generation="apple9",
    )
    assert v_imp.passed is True
    assert len(v_imp.improvements) == 2
    assert any(i["kind"] == "spill_improved" and i["saved_bytes"] == 288 for i in v_imp.improvements)
    assert any(i["kind"] == "const_device_fixed" for i in v_imp.improvements)
    report_txt = sg.format_audit_report(
        [],
        v_imp,
        host_info=sg.HostMetalInfo(True, "Apple M4 Pro", "apple9", "26.6", True, False),
    )
    assert "IMPROVED:" in report_txt and "288 B -> 0 B" in report_txt

    # Increased legacy spill (288 -> 304) -> FAIL and NOT listed in legacy_spills (P2-5)
    v_inc = sg.evaluate_ratchet(
        [_make_result("m::legacy_spill", spill_bytes=304)],
        mode="baseline",
        baseline=baseline,
        gpu_generation="apple9",
    )
    assert v_inc.passed is False
    assert any(f["kind"] == "spill_regression" and f["delta_bytes"] == 16 for f in v_inc.failures)
    assert v_inc.legacy_spills == []

    # New unlisted spilling kernel (0 implicit -> 16 B) -> FAIL and NOT in legacy_spills
    v_new_spill = sg.evaluate_ratchet(
        [_make_result("m::brand_new", spill_bytes=16)],
        mode="baseline",
        baseline=baseline,
        gpu_generation="apple9",
    )
    assert v_new_spill.passed is False
    assert any(f["kind"] == "spill_regression" and f["key"] == "m::brand_new" for f in v_new_spill.failures)
    assert v_new_spill.legacy_spills == []

    # New const_device_violation on clean kernel -> FAIL
    v_new_cd = sg.evaluate_ratchet(
        [_make_result("m::clean", spill_bytes=0, const_device_violation=True)],
        mode="baseline",
        baseline=baseline,
        gpu_generation="apple9",
    )
    assert v_new_cd.passed is False
    assert any(f["kind"] == "const_device_violation" and f["key"] == "m::clean" for f in v_new_cd.failures)

    # Missing architecture in baseline -> FAIL loudly (never silent pass!)
    v_missing_arch = sg.evaluate_ratchet(
        [_make_result("m::clean", spill_bytes=0)],
        mode="baseline",
        baseline=baseline,
        gpu_generation="apple10",
    )
    assert v_missing_arch.passed is False
    assert any(f["kind"] == "missing_architecture_baseline" for f in v_missing_arch.failures)

    # Strict mode rejects any >0 B spill or const_device_violation or unregistered module
    v_strict = sg.evaluate_ratchet(
        [_make_result("m::legacy_spill", spill_bytes=16)],
        mode="strict",
        gpu_generation="apple9",
        unregistered_modules=["fast_shared.unregistered_mod"],
    )
    assert v_strict.passed is False
    assert {f["kind"] for f in v_strict.failures} == {"spill", "unregistered_module"}

    # P2-3: build_baseline_document deep-copies preserved archs and sorts deterministically
    existing_multi = {
        "schema_version": 1,
        "architectures": {
            "apple10": {
                "metadata": {"device_name": "Apple M5"},
                "kernels": {"m::nax_only": {"spill_bytes": 64}},
            }
        },
    }
    updated = sg.build_baseline_document(
        [_make_result("m::clean", spill_bytes=0), _make_result("m::legacy", spill_bytes=128)],
        host_info=sg.HostMetalInfo(True, "Apple M4 Pro", "apple9", "26.6", True, False),
        existing_baseline=existing_multi,
    )
    assert list(updated["architectures"].keys()) == ["apple9", "apple10"]
    existing_multi["architectures"]["apple10"]["kernels"]["m::mutated"] = {"spill_bytes": 999}
    assert updated["architectures"]["apple10"]["kernels"] == {"m::nax_only": {"spill_bytes": 64}}
    assert updated["architectures"]["apple9"]["kernels"] == {"m::legacy": {"spill_bytes": 128}}


def test_ast_registry_coverage_repo_direct_import_and_syntax_error(tmp_path: Path) -> None:
    """AST scan covers all 35 repo modules, catches direct ``metal_kernel(...)``, and fails on SyntaxError."""
    unregistered = sg.check_registry_coverage(REPO_ROOT)
    assert unregistered == [], f"Unregistered metal_kernel modules found: {unregistered}"
    discovered = sg.discover_metal_kernel_modules(REPO_ROOT)
    assert len(discovered) >= 35

    # Synthetic repo with attribute call AND direct imported `metal_kernel(...)` call
    fake_attr = tmp_path / "packages" / "fake-pkg" / "src" / "fake_pkg" / "escaped_attr.py"
    fake_attr.parent.mkdir(parents=True)
    fake_attr.write_text(
        "import mlx.core as mx\n"
        "def make():\n"
        "    return mx.fast.metal_kernel(name='k', input_names=['a'], output_names=['b'], source='')\n",
        encoding="utf-8",
    )
    fake_direct = tmp_path / "packages" / "fake-pkg" / "src" / "fake_pkg" / "escaped_direct.py"
    fake_direct.write_text(
        "from mlx.core.fast import metal_kernel\n"
        "def make():\n"
        "    return metal_kernel(name='k', input_names=['a'], output_names=['b'], source='')\n",
        encoding="utf-8",
    )
    missing = sg.check_registry_coverage(tmp_path)
    assert missing == ["fake_pkg.escaped_attr", "fake_pkg.escaped_direct"]

    # P2-4: SyntaxError in scanned source must fail closed instead of silently skipping
    bad_syntax = tmp_path / "packages" / "fake-pkg" / "src" / "fake_pkg" / "broken.py"
    bad_syntax.write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(SyntaxError):
        sg.discover_metal_kernel_modules(tmp_path)


def test_collect_repo_kernels_twice_idempotent_zero_stub_leaks() -> None:
    """Running ``collect_repo_kernels`` twice in-process must leave ZERO ``_CapturedKernelStub`` leaks (P0-2)."""
    from fast_shared import moe_router_metal as mr

    # Verify pre-existing singleton cache value is restored cleanly after capture
    sentinel = object()
    prev_nobias = mr._KERN_NOBIAS
    mr._KERN_NOBIAS = sentinel
    try:
        specs_a = sg.collect_repo_kernels(REPO_ROOT, modules=["fast_shared.moe_router_metal"])
        assert len(specs_a) == 2 and all(s.capture_error is None for s in specs_a)
        assert mr._KERN_NOBIAS is sentinel
        assert sg.find_captured_stub_leaks() == []
    finally:
        mr._KERN_NOBIAS = prev_nobias

    # Full 35-module repo capture TWICE in the same process
    s1 = sg.collect_repo_kernels(REPO_ROOT)
    leaks1 = sg.find_captured_stub_leaks()
    s2 = sg.collect_repo_kernels(REPO_ROOT)
    leaks2 = sg.find_captured_stub_leaks()

    assert len(s1) >= 260
    assert [s.key for s in s1] == [s.key for s in s2]
    assert [s.key for s in s1 if s.capture_error] == []
    assert [s.key for s in s2 if s.capture_error] == []
    assert leaks1 == [], f"Leaked stubs after run 1: {leaks1}"
    assert leaks2 == [], f"Leaked stubs after run 2: {leaks2}"


def test_prewarmed_ops_dict_cache_gc_func_and_lru_stub_detection() -> None:
    """Verify pre-warmed Optional[dict] *_OPS caches, _gc_func exclusion, and @lru_cache stub detection (P1-1, P2-1)."""
    from fast_shared import gdn_kernels as gdn
    from fast_shared import subspace_adapter as sa

    # P1-1a: Pre-warmed Optional[dict] singleton (`subspace_adapter._RESIDUAL_CLAMP_OPS`)
    prev_ops = sa._RESIDUAL_CLAMP_OPS
    try:
        prewarmed_ops = sa._get_residual_norm_clamp_ops()
        assert prewarmed_ops is not None
        assert sa._RESIDUAL_CLAMP_OPS is prewarmed_ops
        specs = sg.collect_repo_kernels(REPO_ROOT, modules=["fast_shared.subspace_adapter"])
        assert [s.key for s in specs if s.capture_error] == []
        captured_keys = {s.key for s in specs}
        assert "fast_shared.subspace_adapter::fs_residual_norm_clamp_fwd" in captured_keys
        assert "fast_shared.subspace_adapter::fs_residual_norm_clamp_bwd" in captured_keys
        assert sa._RESIDUAL_CLAMP_OPS is prewarmed_ops
        assert sg.find_captured_stub_leaks() == []
    finally:
        sa._RESIDUAL_CLAMP_OPS = prev_ops

    # P1-1b: `@mx.compile` functions (`mlx.core._gc_func`) must NEVER be treated as mutable caches
    orig_step_ops = gdn._gdn_step_ops
    assert type(orig_step_ops).__name__ == "_gc_func"
    assert sg._is_kernel_cache_attr("_gdn_step_ops", orig_step_ops) is False
    gdn_specs = sg.collect_repo_kernels(REPO_ROOT, modules=["fast_shared.gdn_kernels"])
    assert len(gdn_specs) >= 4
    assert [s.key for s in gdn_specs if s.capture_error] == []
    assert gdn._gdn_step_ops is orig_step_ops

    # P2-1: `_contains_stub` must detect stubs cached inside `@functools.lru_cache`
    @functools.lru_cache(maxsize=4)
    def _cached_direct(tag: str) -> Any:
        return sg._CapturedKernelStub({"name": tag})

    @functools.lru_cache(maxsize=4)
    def _cached_nested(tag: str) -> Any:
        return {"kernel": sg._CapturedKernelStub({"name": tag})}

    @functools.lru_cache(maxsize=4)
    def _cached_clean(tag: str) -> Any:
        return {"tag": tag}

    assert sg._contains_stub(_cached_direct) is False
    assert sg._contains_stub(_cached_nested) is False
    assert sg._contains_stub(_cached_clean) is False
    _cached_direct("k1")
    _cached_nested("k2")
    _cached_clean("ok")
    assert sg._contains_stub(_cached_direct) is True
    assert sg._contains_stub(_cached_nested) is True
    assert sg._contains_stub(_cached_clean) is False
    _cached_direct.cache_clear()
    _cached_nested.cache_clear()
    assert sg._contains_stub(_cached_direct) is False
    assert sg._contains_stub(_cached_nested) is False


def test_cli_rejects_partial_update_baseline_and_unknown_filters(tmp_path: Path) -> None:
    """CLI must exit 2 on partial/unsafe ``--update-baseline`` and unknown/empty filters (P1-2, P1-3, P2-2)."""
    out_base = tmp_path / "should_not_exist.json"
    bad_invocations = [
        ["--update-baseline", str(out_base), "--packages", "fast-shared"],
        ["--update-baseline", str(out_base), "--modules", "fast_shared.l5_d8"],
        ["--update-baseline", str(out_base), "--packages", ""],
        ["--update-baseline", str(out_base), "--modules", ","],
        ["--update-baseline", str(out_base), "--skip-ast-check"],
        ["--update-baseline", str(out_base), "--strict"],
        ["--strict", "--packages", ""],
        ["--strict", "--modules", ","],
        ["--strict", "--modules", "fast_shared.does_not_exist"],
        ["--strict", "--packages", "fast-does-not-exist"],
        ["--strict", "--packages", "fast-gemma4", "--modules", "fast_shared.l5_d8"],
    ]
    for argv in bad_invocations:
        proc = subprocess.run(
            [sys.executable, str(CLI_SCRIPT), *argv],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, f"Expected exit 2 for {argv}, got {proc.returncode}: {proc.stderr}"
    assert not out_base.exists()


@_REQUIRES_METAL
def test_live_scan_core_zero_spill_modules_and_cli_baseline(tmp_path: Path) -> None:
    """Live CPU-only scan of core zero-spill kernel modules + CLI baseline & JSON output smoke check."""
    core_zero_modules = [
        "fast_shared.gdn_kernels",
        "fast_shared.l5_d8",
        "fast_shared.moe_router_metal",
        "fast_shared.topk_metal",
    ]
    specs = sg.collect_repo_kernels(REPO_ROOT, modules=core_zero_modules)
    assert len(specs) >= 15
    assert sg.find_captured_stub_leaks() == []
    results = sg.audit_kernel_specs(specs, max_workers=4)
    for res in results:
        assert res.status == "ok", f"{res.key} failed: {res.compile_error}"
        assert res.compile_ok is True
        assert res.spill_bytes == 0, f"Unexpected spill in core zero-spill kernel {res.key}: {res.spill_bytes} B"

    # Verify CLI baseline ratchet passes cleanly on scoped modules and emits valid JSON
    assert BASELINE_PATH.is_file(), f"Missing baseline file {BASELINE_PATH}"
    json_out = tmp_path / "spill_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--baseline",
            str(BASELINE_PATH),
            "--modules",
            "fast_shared.gdn_kernels",
            "fast_shared.l5_d8",
            "--jobs",
            "4",
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["verdict"]["passed"] is True
    assert payload["verdict"]["compile_error_count"] == 0
    assert payload["verdict"]["spilling_count"] == 0
