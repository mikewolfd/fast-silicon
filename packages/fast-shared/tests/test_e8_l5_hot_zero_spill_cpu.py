"""Pure-CPU zero-spill & const-device regression tests for hot-path E8 & L5 NAXTile kernels."""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import e8_lattice as e8_mod
from fast_shared import l5_metal as l5_mod
from fast_shared import spill_guard as sg


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _capture_kernel_spec(
    key: str,
    factory: Any,
    *,
    t_metal: str = "bfloat16_t",
    buf_overrides: dict[str, str] | None = None,
    min_gpu_generation: str | None = None,
    requires_metal4: bool = False,
) -> sg.KernelAuditSpec:
    captured: dict[str, Any] = {}
    orig_mk = mx.fast.metal_kernel

    def _spy_mk(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return orig_mk(**kwargs)

    # Clear caches so factory always constructs fresh metal_kernel metadata
    e8_mod._E8_DECODE_KERNELS.clear()
    e8_mod._E8_CL1152_KERNELS.clear()
    e8_mod._SPARSE_KERNEL_CACHE.clear()
    e8_mod._NAX_TILE_KERNEL_CACHE.clear()
    l5_mod._NAX_TILE_KERNELS.clear()
    mx.fast.metal_kernel = _spy_mk
    try:
        factory()
    finally:
        mx.fast.metal_kernel = orig_mk

    assert "source" in captured and "input_names" in captured
    return sg.KernelAuditSpec(
        key=key,
        package="fast-shared",
        module="test_e8_l5_hot_zero_spill_cpu",
        label=key,
        header=str(captured.get("header", "")),
        source=str(captured["source"]),
        input_names=tuple(captured["input_names"]),
        output_names=tuple(captured["output_names"]),
        t_metal=t_metal,
        buf_overrides=dict(buf_overrides or {}),
        min_gpu_generation=min_gpu_generation,
        requires_metal4=requires_metal4,
    )


# ---------------------------------------------------------------------------
# 1. Static MSL Hygiene: Zero Stack-Slot Barriers & Zero Hardcoded const device
# ---------------------------------------------------------------------------


def test_e8_headers_support_constant_address_space_overloads() -> None:
    """Verify E8 decode, cl1152, sparse, and NAX headers handle MLX <= 4 KiB constant promotion."""
    for hdr, fn in (
        (e8_mod._E8_DECODE_HEADER, "load_x4_e8"),
        (e8_mod._E8_CL1152_HEADER, "load_x4_cl1152"),
        (e8_mod._SPARSE_HEADER, "load_x4_grp"),
    ):
        assert f"{fn}(const constant half*" in hdr
        assert f"{fn}(const constant bfloat16_t*" in hdr
        assert f"{fn}(const constant float*" in hdr

    assert "load_u4_e8(const constant uint*" in e8_mod._E8_DECODE_HEADER
    assert "load_u4_cl1152(const constant uint*" in e8_mod._E8_CL1152_HEADER
    assert "load_u2_cl1152(const constant uint*" in e8_mod._E8_CL1152_HEADER
    assert "load_u4_grp(const constant uint*" in e8_mod._SPARSE_HEADER
    assert "load_u2_grp(const constant uint*" in e8_mod._SPARSE_HEADER
    assert "nax_load4(const constant OpT*" in e8_mod._NAX_HEADER
    assert "nax_load4(const constant float*" in e8_mod._NAX_HEADER
    assert "typename InPtr" in e8_mod._NAX_HEADER


@pytest.mark.parametrize(
    "bits,cl1152,compand_mode",
    [
        (3, False, "none"),
        (2, False, "none"),
        (2, False, "wc1_c"),
        (2, True, "none"),
        (2, True, "wc1_c"),
    ],
)
@pytest.mark.parametrize("b_tile", [1, 2, 3, 4])
@pytest.mark.parametrize("use_explicit_lhs", [False, True])
def test_e8_sparse_grouped_msl_zero_const_device_and_empty_tile_guard(
    bits: int,
    cl1152: bool,
    compand_mode: str,
    b_tile: int,
    use_explicit_lhs: bool,
) -> None:
    """Verify sparse grouped MSL has zero hardcoded const device bindings and empty-tile guard."""
    src, _inputs, _hdr, kname = e8_mod._build_sparse_grouped_source(
        b_tile=b_tile,
        bits=bits,
        k_lanes=8,
        symmetric=True,
        use_explicit_lhs=use_explicit_lhs,
        cl1152=cl1152,
        compand_mode=compand_mode,
    )
    assert "const device" not in src, f"Hardcoded const device found in {kname}"
    assert "if (t_len == 0u) return;" in src
    if b_tile >= 2:
        if cl1152:
            expected_fn = (
                "dot_e8_16b_wc1_c_cl1152("
                if compand_mode == "wc1_c"
                else "dot_e8_16b_noshift("
            )
            assert expected_fn in src
        elif compand_mode == "wc1_c":
            assert "dot_e8_16b_wc1_c_grp(" in src
        elif bits == 3:
            assert "decode_e8_24b_h4_grp(" in src
            assert "dot_e8_h4_exact_grp(" in src
        else:
            assert "decode_e8_16b_h4_grp(" in src
            assert "dot_e8_h4_exact_grp(" in src
        if cl1152 or compand_mode != "none" or b_tile == 2:
            assert "if (t_len == 1u)" in src
        else:
            assert "if (t_len == 1u)" not in src
            assert "if (t_len > 1u)" in src


def test_sparse_grouped_rn_matches_kernel_layout() -> None:
    """Ensure host grid RN calculation matches kernel RN for both CL1152 and standard layouts."""
    for bt in (1, 2, 3, 4):
        for cm in ("none", "wc1_c"):
            assert e8_mod._sparse_grouped_rn(bt, cl1152=True, compand_mode=cm) == 4
            src, _, _, _ = e8_mod._build_sparse_grouped_source(
                b_tile=bt, bits=2, k_lanes=8, symmetric=True, use_explicit_lhs=True,
                cl1152=True, compand_mode=cm,
            )
            assert "constexpr uint RN = 4u;" in src
        rn_std = e8_mod._sparse_grouped_rn(bt, cl1152=False, compand_mode="none")
        assert rn_std == (4 if bt == 1 else 2)
        src_std, _, _, _ = e8_mod._build_sparse_grouped_source(
            b_tile=bt, bits=2, k_lanes=8, symmetric=True, use_explicit_lhs=True,
            cl1152=False, compand_mode="none",
        )
        assert f"constexpr uint RN = {rn_std}u;" in src_std


@pytest.mark.parametrize("sk", [16, 32])
@pytest.mark.parametrize("mode_kind,bm,bn,wm,wn", [
    ("dense", 64, 64, 2, 2),
    ("dense", 128, 64, 4, 1),
    ("grouped", 64, 64, 2, 2),
])
def test_naxtile_msl_has_zero_volatile_stack_barrier(
    mode_kind: str,
    bm: int,
    bn: int,
    wm: int,
    wn: int,
    sk: int,
) -> None:
    """Verify neither E8 nor L5 NAXTile emits a stack-spilling `volatile int compiler_barrier`."""
    e8_src, _, _ = e8_mod._build_e8_naxtile_source(
        mode_kind=mode_kind,
        bm=bm,
        bn=bn,
        wm=wm,
        wn=wn,
        sk=sk,
        bits=3,
        symmetric=True,
        dtype=mx.bfloat16,
    )
    assert "volatile int compiler_barrier" not in e8_src
    assert "E8_NAX_NO_UNROLL" in e8_src
    assert "const device" not in e8_src

    l5_src, _, _ = l5_mod._build_l5_naxtile_source(
        mode_kind=mode_kind,
        bm=bm,
        bn=bn,
        wm=wm,
        wn=wn,
        sk=sk,
        box_bits=4,
        symmetric=True,
        use_subgain=True,
        dtype=mx.bfloat16,
        dual_grid=True,
    )
    assert "volatile int compiler_barrier" not in l5_src
    assert "L5_NAX_NO_UNROLL" in l5_src
    assert "const device" not in l5_src


# ---------------------------------------------------------------------------
# 2. Pure-CPU AGX Mach-O Field-14 Zero-Spill & Zero-ConstDev Verification
# ---------------------------------------------------------------------------


def test_e8_and_l5_hot_kernels_zero_spill_macho_audit() -> None:
    """Compile all hot-path E8 & L5 NAXTile kernels via pure-CPU Metal compiler and assert 0 B spill."""
    host_info = sg.detect_host_metal_info()
    if not host_info.available:
        pytest.skip("Metal.framework CPU compiler unavailable on this platform")

    e8_ov = {
        "codes": "const device uint*",
        "scales": "const device half*",
        "cl_fused": "const device uint*",
    }
    specs: list[sg.KernelAuditSpec] = []

    # A) E8 2-bit & 3-bit decode across kl=1, 8, 16, 32, none & wc1_c, bf16 & fp32
    for bits in (2, 3):
        for kl in (1, 8, 16, 32):
            for cm in (("none", "wc1_c") if bits == 2 else ("none",)):
                for t_metal, dtag in (("bfloat16_t", "bf16"), ("half", "fp16")):
                    if kl in (1, 32) and dtag == "fp16":
                        continue
                    specs.append(
                        _capture_kernel_spec(
                            f"e8_{bits}b_dec_kl{kl}_{cm}_{dtag}",
                            lambda b=bits, k=kl, m=cm: e8_mod._get_e8_decode_kernel(b, k, True, m),
                            t_metal=t_metal,
                            buf_overrides=e8_ov,
                        )
                    )

    # B) E8-2b cl1152 decode (0 B + zero const_device)
    for kl in (8, 16):
        for cm in ("none", "wc1_c"):
            specs.append(
                _capture_kernel_spec(
                    f"e8_2b_cl1152_kl{kl}_{cm}_bf16",
                    lambda k=kl, m=cm: e8_mod._get_e8_2b_cl1152_kernel(k, True, m),
                    t_metal="bfloat16_t",
                    buf_overrides=e8_ov,
                )
            )

    # C) E8 sparse grouped bt=2, 4 across all 5 codecs + explicit/implicit LHS
    for bt in (2, 4):
        for bits, cl, cm in (
            (3, False, "none"),
            (2, False, "none"),
            (2, False, "wc1_c"),
            (2, True, "none"),
            (2, True, "wc1_c"),
        ):
            specs.append(
                _capture_kernel_spec(
                    f"e8_sparse_grp_bt{bt}_{bits}b_cl{int(cl)}_{cm}_bf16",
                    lambda bt=bt, b=bits, cl=cl, cm=cm: e8_mod._get_sparse_grouped_kernel(
                        bt, b, 8, True, True, cl1152=cl, compand_mode=cm
                    ),
                    t_metal="bfloat16_t",
                    buf_overrides=e8_ov,
                )
            )

    # D) Apple10 NAXTile kernels (both audited sk=16 and production sk=32!)
    gen_str = str(host_info.gpu_generation or "")
    gen_num = int(gen_str[5:]) if gen_str.startswith("apple") and gen_str[5:].isdigit() else 0
    if gen_num >= 10:
        for sk in (16, 32):
            specs.append(
                _capture_kernel_spec(
                    f"e8_naxtile_bm64_3b_sk{sk}_bf16",
                    lambda sk=sk: e8_mod._get_e8_naxtile_kernel(
                        mode_kind="dense", bm=64, bn=64, wm=2, wn=2, sk=sk,
                        bits=3, symmetric=True, dtype=mx.bfloat16,
                    ),
                    t_metal="bfloat16_t",
                    buf_overrides=e8_ov,
                    min_gpu_generation="apple10",
                    requires_metal4=True,
                )
            )
            specs.append(
                _capture_kernel_spec(
                    f"e8_naxtile_bm64_2b_wc1c_sk{sk}_bf16",
                    lambda sk=sk: e8_mod._get_e8_naxtile_kernel(
                        mode_kind="dense", bm=64, bn=64, wm=2, wn=2, sk=sk,
                        bits=2, symmetric=True, dtype=mx.bfloat16, compand_mode="wc1_c",
                    ),
                    t_metal="bfloat16_t",
                    buf_overrides=e8_ov,
                    min_gpu_generation="apple10",
                    requires_metal4=True,
                )
            )
            specs.append(
                _capture_kernel_spec(
                    f"l5_naxtile_dense_bm64_r4_sk{sk}_bf16",
                    lambda sk=sk: l5_mod._get_l5_naxtile_kernel(
                        mode_kind="dense", bm=64, bn=64, wm=2, wn=2, sk=sk,
                        box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, dual_grid=True,
                    ),
                    t_metal="bfloat16_t",
                    min_gpu_generation="apple10",
                    requires_metal4=True,
                )
            )

    results = sg.audit_kernel_specs(specs, max_workers=min(6, os.cpu_count() or 2), host_info=host_info)
    failures: list[str] = []
    for res in results:
        if res.status != "ok":
            failures.append(f"{res.key}: status={res.status} error={res.compile_error}")
            continue
        if res.spill_bytes != 0:
            failures.append(f"{res.key}: spill={res.spill_bytes} B > 0 B")
        if res.const_device_violation:
            failures.append(f"{res.key}: const_device violation ({res.const_device_error})")
        if res.tg_sram_bytes > 32768:
            failures.append(f"{res.key}: tg_sram={res.tg_sram_bytes} B > 32768 B")
        if res.max_threads != 1024:
            failures.append(f"{res.key}: max_threads={res.max_threads} != 1024")
    assert not failures, "Hot-path zero-spill audit failures:\n  " + "\n  ".join(failures)


# ---------------------------------------------------------------------------
# 3. CPU Edge-Case Sanity (N=1, Non-Aligned Shapes, NaN & Tiny-Normal)
# ---------------------------------------------------------------------------


def test_e8_cpu_reference_edge_cases() -> None:
    """Verify CPU E8 reference path across N=1, non-aligned shapes, NaN, and tiny-normal inputs."""
    rng = np.random.default_rng(12345)
    for bits, cm in ((2, "none"), (2, "wc1_c"), (3, "none")):
        w = (rng.standard_normal((2, 1, 64)) * 0.1).astype(np.float32)
        codes, scales = e8_mod.quantize_e8_block(w, bits=bits, symmetric=True, compand_mode=cm, alpha_grid=(1.5,))
        x_np = (rng.standard_normal((3, 64)) * 0.25).astype(np.float32)
        x_np[1, 7] = np.nan
        x_np[2, :] = np.float32(1e-34)
        x = mx.array(x_np, dtype=mx.bfloat16)
        rhs = mx.array([0, 0, 1], dtype=mx.uint32)
        y = e8_mod.gather_qmm_e8(x, codes, scales, rhs, bits=bits, compand_mode=cm)
        mx.eval(y)
        yn = np.asarray(y.astype(mx.float32))
        assert yn.shape == (3, 1)
        assert np.all(np.isfinite(yn[0]))
        assert np.all(np.isnan(yn[1]))
        assert np.all(np.isfinite(yn[2]))
