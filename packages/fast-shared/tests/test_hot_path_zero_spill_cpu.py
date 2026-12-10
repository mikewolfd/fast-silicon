"""Pure-CPU zero-spill AGX Mach-O and source-invariant tests for the 7 hot-path inference kernels.

Covers Track 1 burn-down across 5 modules:
1. ``fast_gpt_oss.kernels``: ``moe_batch_gu_unified``, ``moe_batch_dn_unified``
2. ``fast_gemma4.kernels``: ``g4_slot_reduce_vec4_d256``, ``g4_prefix_ragged_reduce_q8``
3. ``fast_shared.qsa_indexer_32b``: ``qsa_idx_composed_kt4``
4. ``fast_qwen4._qsa_prefill``: ``qsa_prefill_mma_b4_sg2`` (plus ``b8_sg4`` const-device fix)
5. ``fast_shared.exact_linear_kernels``: ``exact_qmv_b4_r8``
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import mlx.core as mx
import pytest

from fast_shared import spill_guard as sg

REPO_ROOT = Path(__file__).resolve().parents[3]
CLI_SCRIPT = REPO_ROOT / "scripts" / "spill_guard.py"

_REQUIRES_METAL = pytest.mark.skipif(
    not sg.is_metal_compiler_available(),
    reason="macOS Metal.framework CPU compiler unavailable",
)


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    pkg_paths = [
        str(REPO_ROOT / "packages" / p / "src")
        for p in ("fast-shared", "fast-gemma4", "fast-gpt-oss", "fast-qwen4")
    ]
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = ":".join(pkg_paths + ([existing] if existing else []))
    env["TMPDIR"] = "/private/tmp"
    return env

_TARGET_MODULES = [
    "fast_gpt_oss.kernels",
    "fast_gemma4.kernels",
    "fast_shared.qsa_indexer_32b",
    "fast_qwen4._qsa_prefill",
    "fast_shared.exact_linear_kernels",
]

_TARGET_ZERO_SPILL_KEYS = (
    "fast_gpt_oss.kernels::moe_batch_gu_unified",
    "fast_gpt_oss.kernels::moe_batch_dn_unified",
    "fast_gemma4.kernels::g4_slot_reduce_vec4_d256",
    "fast_gemma4.kernels::g4_prefix_ragged_reduce_q8",
    "fast_shared.qsa_indexer_32b::qsa_idx_composed_kt4",
    "fast_qwen4._qsa_prefill::qsa_prefill_mma_b4_sg2",
    "fast_shared.exact_linear_kernels::exact_qmv_b4_r8",
)

_TARGET_CONST_DEVICE_CLEAN_KEYS = (
    "fast_gpt_oss.kernels::moe_batch_gu_unified",
    "fast_gpt_oss.kernels::moe_batch_dn_unified",
    "fast_gemma4.kernels::g4_slot_reduce_vec4_d256",
    "fast_gemma4.kernels::g4_prefix_ragged_reduce_q8",
    "fast_shared.qsa_indexer_32b::qsa_idx_composed_kt4",
    "fast_qwen4._qsa_prefill::qsa_prefill_mma_b4_sg2",
    "fast_qwen4._qsa_prefill::qsa_prefill_mma_b8_sg4",
    "fast_shared.exact_linear_kernels::exact_qmv_b4_r8",
)


def _capture_metal_sources(monkeypatch: pytest.MonkeyPatch, build_fn: Any) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    def _stub(**kwargs: Any) -> dict[str, Any]:
        captured.append(dict(kwargs))
        return dict(kwargs)

    monkeypatch.setattr(mx.fast, "metal_kernel", _stub)
    build_fn()
    return captured


def test_hot_path_zero_spill_source_invariants_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify structural zero-spill invariants across all 5 modules on pure CPU (Linux + macOS)."""
    # 1. fast-gpt-oss MoE unified kernels: simdgroup_float8x8 Hot + split Cold (0 B spill, no coop_tensor/C-arrays)
    #    plus zero spurious `volatile int compiler_barrier` stack slots on Apple10 NAXTile kernels.
    from fast_gpt_oss import kernels as gok  # noqa: PLC0415

    sources = gok.render_kernel_sources(gok.KernelSpec(), include_apple10_nax=True)
    for name in ("moe_batch_gu_unified", "moe_batch_dn_unified"):
        src = sources[name]["source"]
        assert "get_destination_cooperative_tensor" not in src, f"{name} must not index cooperative_tensor"
        assert "float acc_g[" not in src and "float acc[" not in src, f"{name} must not stack-index Cold acc[]"
        assert "simdgroup_multiply_accumulate" in src
    for nax_name in ("moe_gu_swiglu_nax_bm64_bn32", "moe_dn_nax_bm64"):
        assert "volatile int compiler_barrier" not in sources[nax_name]["source"], (
            f"{nax_name} must not allocate a volatile stack barrier"
        )

    # 2. fast-gemma4 split-KV reduce kernels: TG SRAM tg_weights[32], zero private weights[] array
    from fast_gemma4 import kernels as g4k  # noqa: PLC0415

    g4k._VEC4_REDUCE_KERNELS.clear()
    g4k._PREFIX_RAGGED_REDUCE_KERNELS.clear()
    try:
        for d in (64, 256, 512):
            caps = _capture_metal_sources(monkeypatch, lambda dd=d: g4k._get_slot_reduce_kernel_vec4(dd, 8))
            src = caps[-1]["source"]
            if d >= 128:
                assert f"threadgroup float tg_weights[{(d // 4) // 32}][32];" in src
                assert "simdgroup_barrier(mem_flags::mem_threadgroup);" in src
            else:
                assert "threadgroup float tg_weights[32];" in src
            assert "float weights[" not in src
            assert "const device bfloat4*" not in src
            assert "_g4_as_bf4(" in src
        caps_rag = _capture_metal_sources(monkeypatch, lambda: g4k._get_prefix_ragged_reduce_kernel(8))
        src_rag = caps_rag[-1]["source"]
        assert "threadgroup float tg_weights[32];" in src_rag
        assert "float weights[" not in src_rag
    finally:
        g4k._VEC4_REDUCE_KERNELS.clear()
        g4k._PREFIX_RAGGED_REDUCE_KERNELS.clear()

    # 3. fast-shared QSA composed indexer: fully unrolled g & bp (`#pragma unroll`) + weighted-popcount
    #    integer identity + cv4[g] direct indexing + address-space clean.
    from fast_shared import qsa_indexer_32b as qi  # noqa: PLC0415

    qi._build_single_launch_indexer_composed_kernel.cache_clear()
    try:
        caps_qi = _capture_metal_sources(
            monkeypatch,
            lambda: qi._build_single_launch_indexer_composed_kernel(k_tile=4, jensen_mode="linear"),
        )
        src_qi = caps_qi[-1]["source"]
        assert "1905 - 2 * int(w0)" in src_qi
        assert "const float cv[4]" not in src_qi
        assert "const device " not in src_qi
    finally:
        qi._build_single_launch_indexer_composed_kernel.cache_clear()

    # 4. fast-qwen4 QSA MMA b4_sg2: bank-free half2 TG Qs + tg_u + uint2/uint4 g-outer ILP2; b8_sg4 const-device clean
    from fast_qwen4 import _qsa_prefill as qpf  # noqa: PLC0415

    src_b4_sg2, _ = qpf._gqa8_mma_source(4, 2)
    assert "threadgroup half2 Qs[2][16][32];" in src_b4_sg2
    assert "threadgroup uint tg_u[12];" in src_b4_sg2
    assert "_mma_as_u32x2(" in src_b4_sg2 and "_mma_as_u32x4(" in src_b4_sg2
    assert "const device " not in src_b4_sg2
    for bits in (8, 16):
        src_sg2, _ = qpf._gqa8_mma_source(bits, 2)
        assert "const device " not in src_sg2
    src_b8_sg4, _ = qpf._gqa8_mma_source(8, 4)
    assert "const device " not in src_b8_sg4
    assert "_mma_as_u8(" in src_b8_sg4 and "_mma_as_u8x2(" in src_b8_sg4

    # 5. fast-shared exact_linear_kernels plain/qmv_fast R>=4: 2-row chunked weight-first, no x_th[R][VPT]
    from fast_shared import exact_linear_kernels as elk  # noqa: PLC0415

    elk._MULTI_ROW_QMV_KERNELS.clear()
    try:
        for bits in (2, 4, 8):
            caps_el = _capture_metal_sources(
                monkeypatch,
                lambda b=bits: elk._get_multi_row_qmv_kernel(8, 2048, 2048, 64, b, "qmv_fast"),
            )
            src_el = caps_el[-1]["source"]
            assert "float x_th[" not in src_el
            assert "for (int row_base = 0; row_base < n_rows_tile; row_base += 2)" in src_el
    finally:
        elk._MULTI_ROW_QMV_KERNELS.clear()


@_REQUIRES_METAL
def test_hot_path_seven_kernels_zero_macho_spill_cpu(tmp_path: Path) -> None:
    """Verify via pure-CPU Metal AGX Mach-O Field-14 CLI audit that all 7 target kernels have 0 B spill."""
    json_out = tmp_path / "hot_spill.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--baseline",
            str(REPO_ROOT / "configs" / "metal_spill_baseline.json"),
            "--modules",
            *_TARGET_MODULES,
            "--jobs",
            "6",
            "--json-out",
            str(json_out),
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"spill_guard CLI exited {proc.returncode}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert json_out.exists(), f"spill_guard CLI failed to emit JSON:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report.get("verdict", {}).get("passed") is True, (
        f"spill_guard ratchet verdict failed: {report.get('verdict')}"
    )
    results = report["results"]
    res_by_key = {r["key"]: r for r in results}

    non_ok = [
        (r["key"], r["status"], r.get("compile_error") or r.get("const_device_error"))
        for r in results
        if r["status"] not in ("ok", "skipped")
    ]
    assert not non_ok, f"Non-ok audited kernels in target modules: {non_ok}"

    for key in _TARGET_ZERO_SPILL_KEYS:
        assert key in res_by_key, f"Target kernel missing from spill_guard registry: {key}"
        r = res_by_key[key]
        assert r["status"] == "ok", f"{key} failed audit: status={r['status']}, err={r.get('compile_error')}"
        assert r["spill_bytes"] == 0, f"{key} spilled {r['spill_bytes']} B"
        assert r["tg_sram_bytes"] is not None and r["tg_sram_bytes"] <= 32768, (
            f"{key} TG SRAM {r['tg_sram_bytes']} B > 32 KiB"
        )
        assert r["max_threads"] == 1024, f"{key} max_threads={r['max_threads']} != 1024"

    for key in _TARGET_CONST_DEVICE_CLEAN_KEYS:
        r = res_by_key[key]
        assert not r["const_device_violation"], (
            f"{key} regressed const_device_violation: {r.get('const_device_error')}"
        )

    # Confirm zero >0 B spills remain across all audited non-skipped kernels in these 5 modules.
    spilling = [
        (r["key"], r["spill_bytes"])
        for r in results
        if r["status"] == "ok" and (r["spill_bytes"] or 0) > 0
    ]
    assert not spilling, f"Unexpected >0 B spills in target modules: {spilling}"


@_REQUIRES_METAL
def test_hot_path_extended_variants_zero_macho_spill_cpu() -> None:
    """Verify additional non-default shapes/modes of modified kernels also compile with 0 B spill."""
    probe = """
from dataclasses import replace
import json
from pathlib import Path
from fast_shared import spill_guard as sg
from fast_gemma4 import kernels as g4k
from fast_qwen4 import _qsa_prefill as qpf
from fast_shared import exact_linear_kernels as elk
from fast_shared import qsa_indexer_32b as qi

repo_root = Path(%r)
host_info = sg.detect_host_metal_info()
specs = sg.collect_repo_kernels(repo_root, modules=%r)
by_key = {s.key: s for s in specs}
extra_specs = []

base_g4 = by_key["fast_gemma4.kernels::g4_slot_reduce_vec4_d256"]
for d in (64, 128, 512):
    rec = sg._capture_kernels(lambda dd=d: g4k._get_slot_reduce_kernel_vec4(dd, 8))[0]
    extra_specs.append(
        replace(
            base_g4,
            key=f"fast_gemma4.kernels::g4_slot_reduce_vec4_d{d}",
            label=f"g4_slot_reduce_vec4_d{d}",
            source=rec["source"],
            header=rec["header"],
        )
    )

base_qi = by_key["fast_shared.qsa_indexer_32b::qsa_idx_composed_kt4"]
for kt in (2, 4):
    for jm in ("linear", "gauss"):
        rec = sg._capture_kernels(lambda k=kt, j=jm: qi._build_single_launch_indexer_composed_kernel(k_tile=k, jensen_mode=j))[0]
        extra_specs.append(
            replace(
                base_qi,
                key=f"fast_shared.qsa_indexer_32b::qsa_idx_composed_kt{kt}_{jm}",
                label=f"qsa_idx_composed_kt{kt}_{jm}",
                source=rec["source"],
                header=rec["header"],
            )
        )

base_qp = by_key["fast_qwen4._qsa_prefill::qsa_prefill_mma_b4_sg2"]
rec_b8 = sg._capture_kernels(lambda: qpf._gqa8_mma_kernel(8, 2))[0]
extra_specs.append(
    replace(
        base_qp,
        key="fast_qwen4._qsa_prefill::qsa_prefill_mma_b8_sg2",
        label="qsa_prefill_mma_b8_sg2",
        source=rec_b8["source"],
        header=rec_b8["header"],
    )
)

base_el = by_key["fast_shared.exact_linear_kernels::exact_qmv_b4_r8"]
el_matrix = (
    ("fast_stream", 4, 8),
    ("fast_stream", 2, 8),
    ("fast_stream", 8, 8),
    ("plain_stream", 2, 4),
    ("plain_stream", 2, 8),
    ("plain_stream", 4, 8),
    ("plain", 2, 8),
    ("qmv_fast", 2, 4),
    ("qmv_fast", 2, 8),
    ("qmv_fast", 4, 4),
    ("qmv_fast", 4, 8),
    ("qmv_fast", 8, 4),
    ("qmv_fast", 8, 8),
)
for variant, bits, nr in el_matrix:
    rec = sg._capture_kernels(
        lambda v=variant, b=bits, n=nr: elk._get_multi_row_qmv_kernel(n, 2048, 2048, 64, b, v)
    )[0]
    extra_specs.append(
        replace(
            base_el,
            key=f"fast_shared.exact_linear_kernels::exact_qmv_{variant}_b{bits}_r{nr}",
            label=f"exact_qmv_{variant}_b{bits}_r{nr}",
            source=rec["source"],
            header=rec["header"],
        )
    )

results = sg.audit_kernel_specs(extra_specs, max_workers=6, host_info=host_info)
out = [
    {
        "key": r.key,
        "status": r.status,
        "spill_bytes": r.spill_bytes,
        "tg_sram_bytes": r.tg_sram_bytes,
        "const_device_violation": r.const_device_violation,
        "const_device_error": r.const_device_error,
        "max_threads": r.max_threads,
        "compile_error": r.compile_error,
    }
    for r in results
]
print("EXTENDED_JSON:" + json.dumps(out))
""" % (str(REPO_ROOT), _TARGET_MODULES)

    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    payload_line = next(ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("EXTENDED_JSON:"))
    results = json.loads(payload_line[len("EXTENDED_JSON:") :])
    assert len(results) == 21
    assert len({r["key"] for r in results}) == len(results), "Duplicate keys in extended spill specs"
    for r in results:
        assert r["status"] == "ok", f"{r['key']} failed: {r['compile_error']}"
        assert r["spill_bytes"] == 0, f"{r['key']} spilled {r['spill_bytes']} B"
        assert r["tg_sram_bytes"] is not None and r["tg_sram_bytes"] <= 32768, (
            f"{r['key']} TG SRAM {r['tg_sram_bytes']} B > 32 KiB"
        )
        assert not r["const_device_violation"], f"{r['key']} const_device viol: {r['const_device_error']}"
        assert r["max_threads"] == 1024
