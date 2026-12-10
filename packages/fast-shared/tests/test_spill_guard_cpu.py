"""Pure-CPU tests for ``fast-spill-guard`` (Mach-O Field-14 spill parser, const-device guard, ratchet, AST check)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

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


def test_parse_agx_binary_metadata_fail_closed_on_invalid_bytes() -> None:
    """Invalid/truncated archive bytes must return ``stack_spill_bytes=None`` instead of silently reporting 0."""
    meta = sg.parse_agx_binary_metadata(b"not-a-valid-macho-archive")
    assert meta.stack_spill_bytes is None
    assert meta.macho_count == 0
    assert meta.text_bytes is None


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


@_REQUIRES_METAL
def test_const_device_constant_buffer_crash_detection() -> None:
    """Detect ``const device T*`` binding crashes under MLX's ``<= 4 KiB`` constant-buffer promotion."""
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
    assert "const constant" in res_bug.const_device_error or "const device" in res_bug.const_device_error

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


def test_ratchet_enforcement_strict_and_shrink_only_baseline() -> None:
    """Verify strict mode and shrink-only baseline ratchet (fail new/increased, pass equal/decreased)."""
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

    # Increased legacy spill (288 -> 304) -> FAIL
    v_inc = sg.evaluate_ratchet(
        [_make_result("m::legacy_spill", spill_bytes=304)],
        mode="baseline",
        baseline=baseline,
        gpu_generation="apple9",
    )
    assert v_inc.passed is False
    assert any(f["kind"] == "spill_regression" and f["delta_bytes"] == 16 for f in v_inc.failures)

    # New unlisted spilling kernel (0 implicit -> 16 B) -> FAIL
    v_new_spill = sg.evaluate_ratchet(
        [_make_result("m::brand_new", spill_bytes=16)],
        mode="baseline",
        baseline=baseline,
        gpu_generation="apple9",
    )
    assert v_new_spill.passed is False
    assert any(f["kind"] == "spill_regression" and f["key"] == "m::brand_new" for f in v_new_spill.failures)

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

    # build_baseline_document preserves other GPU architectures while updating host generation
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
    assert "apple9" in updated["architectures"] and "apple10" in updated["architectures"]
    assert updated["architectures"]["apple10"]["kernels"] == {"m::nax_only": {"spill_bytes": 64}}
    assert updated["architectures"]["apple9"]["kernels"] == {"m::legacy": {"spill_bytes": 128}}


def test_ast_registry_coverage_repo_and_synthetic_escape(tmp_path: Path) -> None:
    """Every ``mx.fast.metal_kernel`` module in the repo must be registered, and new unregistered files must fail."""
    unregistered = sg.check_registry_coverage(REPO_ROOT)
    assert unregistered == [], f"Unregistered metal_kernel modules found: {unregistered}"
    discovered = sg.discover_metal_kernel_modules(REPO_ROOT)
    assert len(discovered) >= 35

    # Synthetic repo with an unregistered kernel file must be flagged immediately
    fake_file = tmp_path / "packages" / "fake-pkg" / "src" / "fake_pkg" / "escaped_kernel.py"
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text(
        "import mlx.core as mx\n"
        "def make():\n"
        "    return mx.fast.metal_kernel(name='k', input_names=['a'], output_names=['b'], source='')\n",
        encoding="utf-8",
    )
    missing = sg.check_registry_coverage(tmp_path)
    assert missing == ["fake_pkg.escaped_kernel"]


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
    results = sg.audit_kernel_specs(specs, max_workers=4)
    for res in results:
        assert res.status == "ok", f"{res.key} failed: {res.compile_error}"
        assert res.compile_ok is True
        assert res.spill_bytes == 0, f"Unexpected spill in core zero-spill kernel {res.key}: {res.spill_bytes} B"

    # Also verify CLI baseline ratchet passes cleanly on scoped modules and emits valid JSON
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
