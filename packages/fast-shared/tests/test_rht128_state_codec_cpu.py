"""Pure-CPU tests for RHT-128 + StateTier resting GDN state codec (`fs-u342` Part A)."""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any
import zlib

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import _state_codec_neon as sc
from fast_shared.prefix_disk import (
    BLOB_ALIGN,
    FORMAT_VERSION,
    LOOMKV_BLOB_CODEC,
    MAGIC,
    PAGE_ALIGN,
    RHT128_STATETIER_BLOB_CODEC,
    PrefixDiskStore,
    _PREAMBLE_FMT,
    _PREAMBLE_SIZE,
    resolve_snapshot_codec,
)
from fast_shared.prefix_tree import ROOT_KEY, chain_key


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _snr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    err64 = ref64 - approx.astype(np.float64)
    sig = float(np.sum(ref64 * ref64))
    noise = float(np.sum(err64 * err64))
    if noise == 0.0:
        return float("inf")
    if sig == 0.0:
        return 0.0
    return 10.0 * math.log10(sig / noise)


def _assert_mx_bit_exact(a: mx.array, b: mx.array) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    if int(a.nbytes) == 0:
        return
    au = mx.contiguous(a).reshape(-1).view(mx.uint8)
    bu = mx.contiguous(b).reshape(-1).view(mx.uint8)
    mx.eval(au, bu)  # guard: allow-eval
    assert bool(mx.array_equal(au, bu).item())


def _read_pfx_header_json(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    hdr_json_len = struct.unpack(_PREAMBLE_FMT, raw[:_PREAMBLE_SIZE])[3]
    return json.loads(raw[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_json_len].decode("utf-8"))


def _collect_mx_nodes(node: object, out: list[dict[str, Any]]) -> None:
    if isinstance(node, dict):
        if node.get("__t") == "mx":
            out.append(node)
            return
        for v in node.values():
            _collect_mx_nodes(v, out)
    elif isinstance(node, list):
        for it in node:
            _collect_mx_nodes(it, out)


def _build_seven_gdn_regimes(
    rng: np.random.Generator,
    shape: tuple[int, ...] = (32, 128, 128),
) -> dict[str, np.ndarray]:
    v_shape = shape[:-1] + (1,)
    k_shape = shape[:-2] + (1, shape[-1])
    v_sc = np.exp(rng.normal(0.0, 0.75, size=v_shape)).astype(np.float32)
    k_sc = np.ones(k_shape, dtype=np.float32)
    for idx in np.ndindex(shape[:-2]):
        cols = rng.choice(shape[-1], size=3, replace=False)
        k_sc[idx + (0, cols)] = rng.uniform(5.0, 8.0, size=3).astype(np.float32)

    s_1hot = v_sc * np.float32(0.1) * rng.standard_normal(shape, dtype=np.float32)
    s_1hot[..., 7] += v_sc[..., 0] * np.float32(12.0)

    u_lr = rng.standard_normal(shape[:-1] + (4,), dtype=np.float32) * v_sc
    v_lr = rng.standard_normal(shape[:-2] + (4, shape[-1]), dtype=np.float32)
    s_lr = np.matmul(u_lr, v_lr).astype(np.float32)

    return {
        "1_gaussian": rng.standard_normal(shape, dtype=np.float32),
        "2_student_t_crest5p5": v_sc * rng.standard_t(df=3.8, size=shape).astype(np.float32),
        "3_key_outlier_3ch": v_sc * k_sc * rng.standard_normal(shape, dtype=np.float32),
        "4_extreme_crest7": v_sc * rng.standard_t(df=2.8, size=shape).astype(np.float32),
        "5_adv_dc_coherent": v_sc * (np.float32(0.25) * rng.standard_normal(shape, dtype=np.float32) + np.float32(1.0)),
        "6_adv_1hot_impulse": s_1hot,
        "7_low_rank_r4": s_lr,
    }


def _rewrite_pfxs_with_tampered_header(path: Path, hdr_mutator: Any) -> None:
    """Rewrite a valid `.pfxs` with a mutated header JSON and recomputed valid CRC32s (tests schema validator)."""
    raw = path.read_bytes()
    (
        magic,
        ver,
        flags,
        hdr_len,
        chunks_off,
        chunks_len,
        snap_off,
        snap_len,
        chunks_crc,
        snap_crc,
        _old_hdr_crc,
    ) = struct.unpack(_PREAMBLE_FMT, raw[:_PREAMBLE_SIZE])
    assert magic == MAGIC and ver == FORMAT_VERSION
    hdr = json.loads(raw[_PREAMBLE_SIZE : _PREAMBLE_SIZE + hdr_len].decode("utf-8"))
    hdr_mutator(hdr)
    new_hdr_bytes = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    new_hdr_aligned = ((_PREAMBLE_SIZE + len(new_hdr_bytes) + PAGE_ALIGN - 1) // PAGE_ALIGN) * PAGE_ALIGN
    snap_section = raw[snap_off:]
    new_chunks_off = new_hdr_aligned
    new_snap_off = new_hdr_aligned
    pre_no_crc = struct.pack(
        "<8sIIIQQQQII",
        magic,
        ver,
        flags,
        len(new_hdr_bytes),
        new_chunks_off,
        chunks_len,
        new_snap_off,
        snap_len,
        chunks_crc,
        snap_crc,
    )
    new_hdr_crc = zlib.crc32(pre_no_crc) & 0xFFFFFFFF
    new_hdr_crc = zlib.crc32(new_hdr_bytes, new_hdr_crc) & 0xFFFFFFFF
    preamble = pre_no_crc + struct.pack("<I", new_hdr_crc)
    pad = bytes(new_hdr_aligned - (_PREAMBLE_SIZE + len(new_hdr_bytes)))
    path.write_bytes(preamble + new_hdr_bytes + pad + snap_section)


def test_state_codec_stdlib_only_top_level_import_and_zero_warning_compile_cpu(tmp_path: Path) -> None:
    """Verify stdlib-only top-level import, zero-warning strict C++17 compile, and atomic dylib cache."""
    mod_path = Path(sc.__file__).resolve()
    code = (
        "import sys, importlib.util\n"
        f"sp = importlib.util.spec_from_file_location('_iso_sc', {str(mod_path)!r})\n"
        "m = importlib.util.module_from_spec(sp)\n"
        "sys.modules[sp.name] = m\n"
        "sp.loader.exec_module(m)\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "assert 'numpy' not in sys.modules and 'pickle' not in sys.modules\n"
        "print('OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-B", "-I", "-S", "-c", code], text=True).strip()
    assert out == "OK"

    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler expected on test host"

    cpp_src = sc.get_state_codec_cpp_source()
    with tempfile.TemporaryDirectory() as td:
        cpp_path = Path(td) / "state_codec.cpp"
        cpp_path.write_text(cpp_src, encoding="utf-8")
        ext = ".dylib" if platform.system().lower() == "darwin" else ".so"
        targets = [("portable", ["-DSTATE_CODEC_FORCE_PORTABLE=1", "-pthread"])]
        if platform.machine().lower() in ("arm64", "aarch64"):
            extra = ["-mcpu=native"] if platform.system().lower() == "darwin" else ["-pthread"]
            targets.insert(0, ("native_neon", extra))
        for name, extra_flags in targets:
            out_so = Path(td) / f"lib_{name}{ext}"
            res = subprocess.run(
                [
                    cxx,
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                    "-Werror",
                    *extra_flags,
                    str(cpp_path),
                    "-o",
                    str(out_so),
                ],
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"Strict C++17 compile failed for {name}:\n{res.stderr}"
            assert res.stderr.strip() == "", f"Unexpected warnings for {name}:\n{res.stderr}"

    cache_dir = tmp_path / "dylib_cache"
    isa_port, lib_port = sc.get_state_codec_lib(force_portable=True, force_rebuild=True, cache_dir=cache_dir)
    assert isa_port == "portable_cpp" and lib_port is not None
    isa_nat, lib_nat = sc.get_state_codec_lib(force_portable=False, force_rebuild=True, cache_dir=cache_dir)
    assert lib_nat is not None
    if platform.machine().lower() in ("arm64", "aarch64"):
        assert isa_nat == "neon"
    # Atomic cache must leave zero stray .tmp_* artifacts
    leftovers = [p.name for p in cache_dir.iterdir() if p.name.startswith(".tmp_")]
    assert leftovers == []


def test_rht128_bit_exact_parity_all_7_regimes_neon_portable_numpy_cpu() -> None:
    """Verify 0.0 ULP bit-exact parity across NEON, portable C++17, and NumPy across all 7 regimes + Dk=256."""
    rng = np.random.default_rng(20261210)
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    backends = ("neon", "portable_cpp", "numpy") if is_arm64 else ("portable_cpp", "numpy")

    # 1. Verify C ABI SplitMix64 sign generator matches Python bit-exact across seeds & heads
    _, lib_nat = sc.get_state_codec_lib(force_portable=False)
    _, lib_port = sc.get_state_codec_lib(force_portable=True)
    assert lib_nat is not None and lib_port is not None
    for layer_idx in (0, 1, 17, 29):
        seed = sc.derive_layer_seed(sc.RHT128_DEFAULT_SEED, layer_idx)
        for head_idx in (0, 1, 7, 31):
            py_s = sc.rht128_signs(seed, head_idx)
            c_nat = np.empty((128,), dtype=np.float32)
            c_port = np.empty((128,), dtype=np.float32)
            lib_nat.state_codec_fill_signs_128(ctypes.c_uint64(seed), ctypes.c_uint64(head_idx), c_nat.ctypes.data)
            lib_port.state_codec_fill_signs_128(ctypes.c_uint64(seed), ctypes.c_uint64(head_idx), c_port.ctypes.data)
            assert np.array_equal(py_s.view(np.uint32), c_nat.view(np.uint32))
            assert np.array_equal(py_s.view(np.uint32), c_port.view(np.uint32))

    # 2. All 7 realistic + adversarial regimes at full single-layer GDN shape (32, 128, 128)
    regimes = _build_seven_gdn_regimes(rng, shape=(32, 128, 128))
    for name, arr in regimes.items():
        seed = sc.derive_layer_seed(sc.RHT128_DEFAULT_SEED, 3)
        ref_enc = sc.rht128_encode(arr, seed=seed, backend="numpy")
        ref_dec = sc.rht128_decode(ref_enc.codes_i8, ref_enc.scales_u16, shape=arr.shape, seed=seed, backend="numpy")

        true_snr = _snr_db(arr, ref_dec)
        assert true_snr >= 45.0, f"{name}: expected >= 45.0 dB SNR, got {true_snr:.3f} dB"
        assert abs(ref_enc.snr_db - true_snr) < 0.01, f"{name}: Parseval mismatch {ref_enc.snr_db} vs {true_snr}"
        assert ref_enc.raw_nbytes / ref_enc.compressed_nbytes == pytest.approx(4.0 / 1.0625, rel=1e-6)
        assert not ref_enc.has_nonfinite

        for bk in backends:
            for nt in (1, 4, 8):
                enc = sc.rht128_encode(arr, seed=seed, n_threads=nt, backend=bk)
                assert np.array_equal(enc.codes_i8, ref_enc.codes_i8), f"{name} codes mismatch ({bk}, {nt}T)"
                assert np.array_equal(enc.scales_u16, ref_enc.scales_u16), f"{name} scales mismatch ({bk}, {nt}T)"
                assert abs(enc.snr_db - ref_enc.snr_db) < 1e-3
                dec = sc.rht128_decode(
                    enc.codes_i8,
                    enc.scales_u16,
                    shape=arr.shape,
                    seed=seed,
                    n_threads=nt,
                    backend=bk,
                )
                assert np.array_equal(dec.view(np.uint32), ref_dec.view(np.uint32)), (
                    f"{name} 0-ULP decode mismatch ({bk}, {nt}T)"
                )

    # 3. 4D asymmetric Dv=64, multi-block Dk=256, and pre-allocated out_codes/out_scales/out buffers
    arr4d = rng.standard_normal((1, 8, 64, 256), dtype=np.float32)
    out_q = np.empty(arr4d.shape, dtype=np.int8)
    out_s = np.empty((1, 8, 64, 8), dtype=np.uint16)
    out_f = np.empty(arr4d.shape, dtype=np.float32)
    e_ref = sc.rht128_encode(arr4d, seed=12345, backend="numpy")
    d_ref = sc.rht128_decode(e_ref.codes_i8, e_ref.scales_u16, shape=arr4d.shape, seed=12345, backend="numpy")
    for bk in backends:
        e_bk = sc.rht128_encode(arr4d, seed=12345, backend=bk, out_codes=out_q, out_scales=out_s)
        assert e_bk.codes_i8 is out_q and e_bk.scales_u16 is out_s
        assert np.array_equal(out_q, e_ref.codes_i8)
        assert np.array_equal(out_s, e_ref.scales_u16)
        d_bk = sc.rht128_decode(out_q, out_s, shape=arr4d.shape, seed=12345, backend=bk, out=out_f)
        assert d_bk is out_f and np.array_equal(out_f.view(np.uint32), d_ref.view(np.uint32))
    assert _snr_db(arr4d, d_ref) >= 45.0


def test_rht128_fp16_edge_cases_adaptive_guards_wire_and_c_abi_cpu() -> None:
    """Verify FP16 bit-exact conversion, NaN/Inf/subnormal/overflow guards, wire framing, and C ABI bounds."""
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    backends = ("neon", "portable_cpp", "numpy") if is_arm64 else ("portable_cpp", "numpy")

    # 1. Exhaustive all 65,536 IEEE-754 binary16 decode patterns & critical f32->f16 rounding boundaries
    all_u16 = np.arange(65536, dtype=np.uint16)
    with np.errstate(over="ignore", invalid="ignore"):
        ref_f32 = all_u16.view(np.float16).astype(np.float32)
    boundary_f32 = np.array(
        [
            0.0,
            -0.0,
            2.0**-26,
            2.0**-25,  # exact halfway between 0 and min subnormal -> ties to even (0)
            np.nextafter(np.float32(2.0**-25), np.float32(1.0)),  # rounds to 0x0001
            2.0**-24,
            2.0**-15,
            np.nextafter(np.float32(2.0**-14), np.float32(0.0)),
            2.0**-14,  # min normal FP16 (0x0400)
            1.0,
            -1.0,
            1.0 + 2.0**-11,  # ties to even -> 1.0
            1.0 + 2.0**-10 + 2.0**-11,  # ties to even -> 1.0 + 2^-9
            65504.0,
            65519.0,  # rounds to 65504.0
            65520.0,  # rounds to +Inf -> triggers overflow guard!
            -65520.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=np.float32,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        ref_b_u16 = boundary_f32.astype(np.float16).view(np.uint16)

    for bk in ("neon", "portable_cpp") if is_arm64 else ("portable_cpp",):
        _, lib = sc.get_state_codec_lib(force_portable=(bk == "portable_cpp"))
        assert lib is not None
        out_f32 = np.empty_like(ref_f32)
        assert lib.state_codec_fp16_decode(all_u16.ctypes.data, out_f32.ctypes.data, ctypes.c_int64(all_u16.size), 4) == 0
        # Compare finite patterns bit-exact and NaN positions identically
        fin_mask = np.isfinite(ref_f32)
        assert np.array_equal(out_f32[fin_mask].view(np.uint32), ref_f32[fin_mask].view(np.uint32))
        assert np.array_equal(np.isnan(out_f32), np.isnan(ref_f32))
        assert np.array_equal(np.isinf(out_f32), np.isinf(ref_f32))

        out_b_u16 = np.empty_like(ref_b_u16)
        c_nf = ctypes.c_int(0)
        assert (
            lib.state_codec_fp16_encode(
                boundary_f32.ctypes.data,
                out_b_u16.ctypes.data,
                ctypes.c_int64(boundary_f32.size),
                1,
                None,
                None,
                ctypes.byref(c_nf),
            )
            == 0
        )
        assert c_nf.value == 1
        # Finite + Inf elements match NumPy float16 bit-exact; NaN is a valid FP16 NaN
        non_nan = ~np.isnan(boundary_f32)
        assert np.array_equal(out_b_u16[non_nan], ref_b_u16[non_nan]), f"FP16 rounding mismatch on {bk}"
        assert (int(out_b_u16[-1]) & 0x7C00) == 0x7C00 and (int(out_b_u16[-1]) & 0x03FF) != 0

        # C ABI fail-closed invalid arguments
        assert lib.state_codec_rht128_encode(0, 0, 0, -1, 0, 0, 1, None, None, None) == -1
        assert lib.state_codec_rht128_encode(0, 0, 0, 4, -1, 0, 1, None, None, None) == -1
        assert lib.state_codec_rht128_encode(0, 0, 0, 4, 0, 0, 1, None, None, None) == -1
        assert lib.state_codec_rht128_encode(0, 0, 0, 0, 0, 0, 1, None, None, None) == 0
        assert lib.state_codec_rht128_decode(0, 0, 0, -1, 0, 0, 1) == -1
        assert lib.state_codec_rht128_decode(0, 0, 0, 4, 0, 0, 1) == -1
        assert lib.state_codec_rht128_decode(0, 0, 0, 0, 0, 0, 1) == 0
        assert lib.state_codec_fp16_encode(0, 0, -1, 1, None, None, None) == -1
        assert lib.state_codec_fp16_encode(0, 0, 4, 1, None, None, None) == -1
        assert lib.state_codec_fp16_encode(0, 0, 0, 1, None, None, None) == 0
        assert lib.state_codec_fp16_decode(0, 0, -1, 1) == -1
        assert lib.state_codec_fp16_decode(0, 0, 4, 1) == -1
        assert lib.state_codec_fp16_decode(0, 0, 0, 1) == 0

    # 2. Adaptive guard tiers across zeros, tiny/subnormal, huge, NaN/Inf, Layer-0, and SNR fallback
    rng = np.random.default_rng(777)
    normal_arr = rng.standard_normal((1, 4, 64, 128), dtype=np.float32)
    small_normal = normal_arr * np.float32(1e-3)  # Uses FP16 subnormal scales cleanly -> >= 45 dB!
    zeros_arr = np.zeros((1, 4, 64, 128), dtype=np.float32)
    empty_arr = np.zeros((0, 4, 64, 128), dtype=np.float32)
    tiny_1e20 = normal_arr * np.float32(1e-20)  # Must NOT underflow SNR to false inf; falls back to fp32!
    tiny_1e30 = normal_arr * np.float32(1e-30)  # Falls back bit-exact to fp32!
    huge_1e37 = normal_arr * np.float32(1e37)  # FWHT & FP16 overflow -> falls back bit-exact to fp32!
    mod_1e5 = normal_arr * np.float32(1e5)  # Exceeds FP16 max (65504), but RHT-128 scale (~787) fits FP16!
    nan_arr = normal_arr.copy()
    nan_arr[0, 1, 5, 19] = np.float32("nan")
    nan_arr[0, 2, 7, 33] = np.float32("inf")
    nan_arr[0, 3, 9, 41] = np.float32("-inf")

    for bk in backends:
        # Layer 0 defaults to FP16 passthrough (~74 dB, 2.0x shrink)
        p_l0 = sc.encode_resting_state(normal_arr, layer_idx=0, backend=bk)
        assert p_l0.mode == "fp16" and p_l0.fp16_passthrough is True and p_l0.fallback_reason == "layer0"
        assert p_l0.snr_db >= 70.0 and p_l0.compressed_nbytes == p_l0.raw_nbytes // 2
        d_l0 = sc.decode_resting_state(p_l0, backend=bk)
        assert _snr_db(normal_arr, d_l0) >= 70.0

        # Layer 0 with FP16 overflow (1e5) drops safely to lossless raw FP32!
        p_l0_ov = sc.encode_resting_state(mod_1e5, layer_idx=0, backend=bk)
        assert p_l0_ov.mode == "fp32" and p_l0_ov.fp16_passthrough is False
        assert np.array_equal(sc.decode_resting_state(p_l0_ov, backend=bk).view(np.uint32), mod_1e5.view(np.uint32))

        # Layer 1 on 1e5 compresses via RHT-128 at >= 45 dB!
        p_l1_1e5 = sc.encode_resting_state(mod_1e5, layer_idx=1, backend=bk)
        assert p_l1_1e5.mode == sc.RHT128_CODEC_NAME and p_l1_1e5.snr_db >= 45.0
        assert _snr_db(mod_1e5, sc.decode_resting_state(p_l1_1e5, backend=bk)) >= 45.0

        # Layer 1 small normal (1e-3) uses FP16 subnormal scales -> >= 45 dB!
        p_small = sc.encode_resting_state(small_normal, layer_idx=1, backend=bk)
        assert p_small.mode == sc.RHT128_CODEC_NAME and p_small.snr_db >= 45.0
        assert _snr_db(small_normal, sc.decode_resting_state(p_small, backend=bk)) >= 45.0

        # Zeros compress cleanly with exact 0.0 output
        p_z = sc.encode_resting_state(zeros_arr, layer_idx=2, backend=bk)
        assert p_z.mode == sc.RHT128_CODEC_NAME and math.isinf(p_z.snr_db)
        d_z = sc.decode_resting_state(p_z, backend=bk)
        assert np.all(d_z == 0.0) and np.all(np.isfinite(d_z))

        # Empty tensor stays fp32 safely
        p_emp = sc.encode_resting_state(empty_arr, layer_idx=1, backend=bk)
        assert p_emp.mode == "fp32" and sc.decode_resting_state(p_emp, backend=bk).shape == empty_arr.shape

        # Tiny 1e-20 / 1e-30 / Huge 1e37 / NaN+Inf fall back bit-exact to lossless fp32!
        for special in (tiny_1e20, tiny_1e30, huge_1e37, nan_arr):
            p_sp = sc.encode_resting_state(special, layer_idx=3, backend=bk)
            assert p_sp.mode == "fp32" and p_sp.fp16_passthrough is False
            d_sp = sc.decode_resting_state(p_sp, backend=bk)
            assert np.array_equal(d_sp.view(np.uint32), special.view(np.uint32))

        # High min_snr_db triggers adaptive FP16 passthrough on layer >= 1
        p_hi = sc.encode_resting_state(normal_arr, layer_idx=4, min_snr_db=55.0, backend=bk)
        assert p_hi.mode == "fp16" and p_hi.fp16_passthrough is True
        assert p_hi.fallback_reason == "snr_below_threshold" and p_hi.snr_db >= 70.0

    # 3. Multi-layer helper + RHT1 binary wire framing round-trip & fail-closed validation
    pkts, mask = sc.encode_resting_state_layers([normal_arr, normal_arr, nan_arr, normal_arr])
    assert mask == 0b0001  # Only Layer 0 is FP16 passthrough (L1 & L3 compressed, L2 NaN -> FP32)
    assert [p.mode for p in pkts] == ["fp16", sc.RHT128_CODEC_NAME, "fp32", sc.RHT128_CODEC_NAME]
    for pkt in pkts:
        wire = sc.pack_resting_state_bytes(pkt)
        unpacked = sc.unpack_resting_state_bytes(wire)
        assert unpacked.mode == pkt.mode and unpacked.shape == pkt.shape and unpacked.fp16_passthrough == pkt.fp16_passthrough
        d_orig = sc.decode_resting_state(pkt)
        d_wire = sc.decode_resting_state(unpacked)
        assert np.array_equal(d_orig.view(np.uint32), d_wire.view(np.uint32))

    valid_wire = sc.pack_resting_state_bytes(pkts[1])
    with pytest.raises(ValueError, match="Truncated"):
        sc.unpack_resting_state_bytes(valid_wire[:10])
    with pytest.raises(ValueError, match="magic"):
        sc.unpack_resting_state_bytes(b"BAD!" + valid_wire[4:])
    with pytest.raises(ValueError, match="version"):
        sc.unpack_resting_state_bytes(b"RHT1\x09" + valid_wire[5:])
    with pytest.raises(ValueError, match="flags"):
        sc.unpack_resting_state_bytes(b"RHT1\x01\x03" + valid_wire[6:])
    with pytest.raises(ValueError, match="mismatch"):
        sc.unpack_resting_state_bytes(valid_wire[:-1])
    with pytest.raises(ValueError, match="mismatch"):
        sc.unpack_resting_state_bytes(valid_wire + b"\x00")


def test_prefix_disk_rht128_pfxs_pfxd_compression_snr_and_passthrough_mask_cpu(tmp_path: Path) -> None:
    """Verify `.pfxs` & `.pfxd` RHT-128 compression (>=3.45x shrink, >=45 dB SNR, Layer-0 FP16 mask, LoomKV co-exist)."""
    rng = np.random.default_rng(4242)
    conv_bf16 = mx.array(rng.standard_normal((1, 3, 512)).astype(np.float32)).astype(mx.bfloat16)
    small_dk64 = mx.array(rng.standard_normal((1, 4, 64, 64)).astype(np.float32))  # Dk=64 not divisible by 128

    # 24-layer realistic heavy-tailed + outlier + DC-coherent GDN snapshot (Layer 0..23)
    regimes = _build_seven_gdn_regimes(rng, shape=(1, 8, 128, 128))
    reg_list = list(regimes.values())
    gdn_24_np = [reg_list[i % len(reg_list)].copy() for i in range(24)]
    gdn_24_mx = [mx.array(a, dtype=mx.float32) for a in gdn_24_np]
    mx.eval(conv_bf16, small_dk64, *gdn_24_mx)  # guard: allow-eval

    snapshot = {
        "aux": (conv_bf16, small_dk64),
        "gdn": tuple((conv_bf16, g) for g in gdn_24_mx),
    }

    store_raw = PrefixDiskStore(
        tmp_path / "raw",
        disk_byte_budget=128 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        snapshot_codec="none",
    )
    store_rht = PrefixDiskStore(
        tmp_path / "rht",
        disk_byte_budget=128 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        snapshot_codec="rht128_vint8_g32_fp16",
    )
    assert store_rht.snapshot_codec == "rht128_vint8_g32_fp16"
    assert store_rht.effective_snapshot_codec == "rht128_vint8_g32_fp16"

    toks = list(range(256))
    ckey = chain_key(ROOT_KEY, toks)
    assert store_raw.put_snapshot(
        chain_key=ckey, depth=4, chunk_tokens=256, tokens=toks, snapshot=snapshot, pin_session=True
    )
    assert store_rht.put_snapshot(
        chain_key=ckey, depth=4, chunk_tokens=256, tokens=toks, snapshot=snapshot, pin_session=True
    )

    raw_sz = (tmp_path / "raw" / f"{ckey}.pfxs").stat().st_size
    rht_sz = (tmp_path / "rht" / f"{ckey}.pfxs").stat().st_size
    shrink_x = raw_sz / rht_sz
    assert shrink_x >= 3.40, f"Expected >= 3.40x .pfxs shrink on 24-layer snapshot, got {shrink_x:.3f}x"

    hdr = _read_pfx_header_json(tmp_path / "rht" / f"{ckey}.pfxs")
    assert hdr["snapshot_codec"] == RHT128_STATETIER_BLOB_CODEC
    assert hdr["rht128_fp16_passthrough_layers"] == [0]
    assert hdr["rht128_fp16_passthrough_mask"] == "0x1"  # Strictly Layer 0 = FP16 passthrough, Layers 1..23 = RHT-128

    nodes: list[dict[str, Any]] = []
    _collect_mx_nodes(hdr["snapshot_schema"], nodes)
    # Identify GDN FP32 128-key-dim nodes (first is Layer 0 -> fp16=1, next 23 -> rht128 int8+scales)
    gdn_nodes = [n for n in nodes if n.get("c") == RHT128_STATETIER_BLOB_CODEC]
    assert len(gdn_nodes) == 24
    assert gdn_nodes[0].get("fp16") == 1
    assert "s_o" not in gdn_nodes[0]
    for nd in gdn_nodes[1:]:
        assert "fp16" not in nd
        assert nd["g"] == 32
        assert int(nd["n"]) == 8 * 128 * 128
        assert int(nd["s_n"]) == (8 * 128 * 128 // 32) * 2
        assert int(nd["s_o"]) == ((int(nd["o"]) + int(nd["n"]) + BLOB_ALIGN - 1) // BLOB_ALIGN) * BLOB_ALIGN

    restored = store_rht.get_snapshot(ckey, expected_depth=4, expected_tokens=toks)
    assert restored is not None
    # Auxiliary conv_state and Dk=64 tensor stay 0.0 ULP bit-exact!
    _assert_mx_bit_exact(conv_bf16, restored["aux"][0])
    _assert_mx_bit_exact(small_dk64, restored["aux"][1])
    for i, ((oc, og), (dc, dg)) in enumerate(zip(snapshot["gdn"], restored["gdn"])):
        _assert_mx_bit_exact(oc, dc)
        assert dg.dtype == mx.float32 and dg.shape == og.shape
        snr = _snr_db(gdn_24_np[i], np.array(dg, dtype=np.float32))
        if i == 0:
            assert snr >= 70.0, f"Layer 0 FP16 passthrough SNR too low: {snr:.2f} dB"
        else:
            assert snr >= 45.0, f"Layer {i} RHT-128 SNR dropped below 45 dB: {snr:.2f} dB"

    st = store_rht.stats()
    assert st["statetier_encoded_tensors"] == 24
    assert st["statetier_decoded_tensors"] == 24
    assert st["statetier_fp16_passthrough_tensors"] == 1
    assert st["statetier_fp16_passthrough_decoded_tensors"] == 1
    assert st["statetier_bytes_saved"] == st["statetier_raw_bytes"] - st["statetier_compressed_bytes"]

    # Co-existence in a single .pfxd: LoomKV BF16 KV chunks + RHT-128 FP32 snapshot + tiny 64 KiB spanning windows!
    kv_bf16_large = mx.array(rng.standard_normal((1, 8, 256, 256)).astype(np.float32)).astype(mx.bfloat16)  # 1 MiB
    chunk_fp32_large = mx.array(rng.standard_normal((1, 4, 64, 128)).astype(np.float32))  # Must stay raw FP32 in chunks!
    shared_l0_l1 = mx.array(rng.standard_normal((1, 4, 64, 128)).astype(np.float32))
    nan_l2 = mx.array(
        np.where(
            np.arange(4 * 64 * 128).reshape(1, 4, 64, 128) == 17,
            np.float32("nan"),
            rng.standard_normal((1, 4, 64, 128)).astype(np.float32),
        )
    )
    span_l3 = mx.array(rng.standard_normal((1, 16, 128, 128)).astype(np.float32))  # ~272 KiB compressed (> 64 KiB window)
    mx.eval(kv_bf16_large, chunk_fp32_large, shared_l0_l1, nan_l2, span_l3)  # guard: allow-eval

    store_span = PrefixDiskStore(
        tmp_path / "span",
        disk_byte_budget=128 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=4 * PAGE_ALIGN,  # 64 KiB windows -> forces spanning active_span decode!
        bf16_codec="auto",
        snapshot_codec="rht128_vint8_g32_fp16",
    )
    toks4 = [list(range(i * 256, (i + 1) * 256)) for i in range(4)]
    k4 = ROOT_KEY
    for row in toks4:
        k4 = chain_key(k4, row)
    snap_span = (shared_l0_l1, shared_l0_l1, nan_l2, span_l3)
    assert store_span.put(
        chain_key=k4,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=chain_key(ROOT_KEY, toks4[0]),
        start_depth=1,
        end_depth=4,
        chunk_tokens=256,
        tokens=toks4,
        chunks=[(kv_bf16_large, chunk_fp32_large), (conv_bf16,), (conv_bf16,), (conv_bf16,)],
        snapshot=snap_span,
        pin_session=True,
    )
    hdr_pfxd = _read_pfx_header_json(tmp_path / "span" / f"{k4}.pfxd")
    c_nodes: list[dict[str, Any]] = []
    _collect_mx_nodes(hdr_pfxd["chunks_schema"], c_nodes)
    assert all(n.get("c") != RHT128_STATETIER_BLOB_CODEC for n in c_nodes)
    assert any(n.get("codec") == LOOMKV_BLOB_CODEC for n in c_nodes)

    loaded = store_span.get(k4, load_snapshot=True)
    assert loaded is not None
    _assert_mx_bit_exact(kv_bf16_large, loaded.chunks[0][0])
    _assert_mx_bit_exact(chunk_fp32_large, loaded.chunks[0][1])
    # Layer 0 = FP16 passthrough (>=70 dB), Layer 1 (aliased) = RHT-128 (>=45 dB), Layer 2 (NaN) = bit-exact FP32, Layer 3 (spanning) = RHT-128 (>=45 dB)
    assert _snr_db(np.array(shared_l0_l1, dtype=np.float32), np.array(loaded.snapshot[0], dtype=np.float32)) >= 70.0
    assert _snr_db(np.array(shared_l0_l1, dtype=np.float32), np.array(loaded.snapshot[1], dtype=np.float32)) >= 45.0
    _assert_mx_bit_exact(nan_l2, loaded.snapshot[2])
    assert _snr_db(np.array(span_l3, dtype=np.float32), np.array(loaded.snapshot[3], dtype=np.float32)) >= 45.0


def test_prefix_disk_rht128_backward_compat_and_fail_closed_corruption_cpu(tmp_path: Path) -> None:
    """Verify full cross-codec backward compatibility (raw / fs-vfzc / rht128) and fail-closed corruption guards."""
    assert resolve_snapshot_codec("rht128_vint8_g32_fp16") == "rht128_vint8_g32_fp16"
    assert resolve_snapshot_codec("statetier_vint8") == "statetier_vint8"
    assert resolve_snapshot_codec("none") == "none"
    assert resolve_snapshot_codec("auto") == "none"

    rng = np.random.default_rng(31415)
    s0 = mx.array(rng.standard_normal((1, 4, 64, 128)).astype(np.float32))
    s1 = mx.array(rng.standard_normal((1, 4, 64, 128)).astype(np.float32))
    s2 = mx.array(rng.standard_normal((1, 4, 64, 128)).astype(np.float32))
    mx.eval(s0, s1, s2)  # guard: allow-eval
    snap = ((None, s0), (None, s1), (None, s2))

    shared_dir = tmp_path / "compat"
    t_raw = list(range(0, 256))
    t_vfzc = list(range(1000, 1256))
    t_rht = list(range(2000, 2256))
    k_raw = chain_key(ROOT_KEY, t_raw)
    k_vfzc = chain_key(ROOT_KEY, t_vfzc)
    k_rht = chain_key(ROOT_KEY, t_rht)

    # Write one snapshot with each of the 3 codecs into the SAME directory
    PrefixDiskStore(shared_dir, disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True, snapshot_codec="none").put_snapshot(
        chain_key=k_raw, depth=4, chunk_tokens=256, tokens=t_raw, snapshot=snap, pin_session=True
    )
    PrefixDiskStore(shared_dir, disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True, snapshot_codec="statetier_vint8").put_snapshot(
        chain_key=k_vfzc, depth=4, chunk_tokens=256, tokens=t_vfzc, snapshot=snap, pin_session=True
    )
    PrefixDiskStore(shared_dir, disk_byte_budget=64 << 20, min_disk_tokens=1024, pin_session=True, snapshot_codec="rht128_vint8_g32_fp16").put_snapshot(
        chain_key=k_rht, depth=4, chunk_tokens=256, tokens=t_rht, snapshot=snap, pin_session=True
    )

    # Every reader codec configuration transparently reads ALL three formats!
    for reader_mode in ("none", "auto", "statetier_vint8", "rht128_vint8_g32_fp16"):
        reader = PrefixDiskStore(
            shared_dir,
            disk_byte_budget=64 << 20,
            min_disk_tokens=1024,
            pin_session=True,
            snapshot_codec=reader_mode,
        )
        g_raw = reader.get_snapshot(k_raw, expected_depth=4, expected_tokens=t_raw)
        g_vfzc = reader.get_snapshot(k_vfzc, expected_depth=4, expected_tokens=t_vfzc)
        g_rht = reader.get_snapshot(k_rht, expected_depth=4, expected_tokens=t_rht)
        assert g_raw is not None and g_vfzc is not None and g_rht is not None
        _assert_mx_bit_exact(s0, g_raw[0][1])
        _assert_mx_bit_exact(s1, g_raw[1][1])
        _assert_mx_bit_exact(s0, g_vfzc[0][1])
        assert _snr_db(np.array(s1, dtype=np.float32), np.array(g_vfzc[1][1], dtype=np.float32)) >= 42.0
        assert _snr_db(np.array(s0, dtype=np.float32), np.array(g_rht[0][1], dtype=np.float32)) >= 70.0
        assert _snr_db(np.array(s1, dtype=np.float32), np.array(g_rht[1][1], dtype=np.float32)) >= 45.0
        assert _snr_db(np.array(s2, dtype=np.float32), np.array(g_rht[2][1], dtype=np.float32)) >= 45.0

    # Fail-closed CRC32 corruption & truncation & tampered-header schema validation on RHT-128 .pfxs
    corrupt_dir = tmp_path / "corrupt"
    c_store = PrefixDiskStore(
        corrupt_dir,
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        snapshot_codec="rht128_vint8_g32_fp16",
    )

    def _write_case(idx: int) -> tuple[str, Path]:
        tok = [idx * 1000 + j for j in range(256)]
        ck = chain_key(ROOT_KEY, tok)
        assert c_store.put_snapshot(
            chain_key=ck, depth=4, chunk_tokens=256, tokens=tok, snapshot=snap, pin_session=True
        )
        return ck, corrupt_dir / f"{ck}.pfxs"

    # 1. Payload bit-flip
    ck1, p1 = _write_case(1)
    raw1 = bytearray(p1.read_bytes())
    raw1[PAGE_ALIGN + 64] ^= 0xA5
    p1.write_bytes(bytes(raw1))
    assert c_store.get_snapshot(ck1, expected_depth=4) is None and not p1.exists()

    # 2. Truncated file
    ck2, p2 = _write_case(2)
    p2.write_bytes(p2.read_bytes()[: PAGE_ALIGN + 33])
    assert c_store.get_snapshot(ck2, expected_depth=4) is None and not p2.exists()

    # 3. Valid CRC32s but tampered schema metadata (must fail-closed in _collect_read_blobs!)
    mutators = [
        lambda h: _first_rht_node(h, fp16=False).__setitem__("g", 64),
        lambda h: _first_rht_node(h, fp16=False).__setitem__("g", "32"),
        lambda h: _first_rht_node(h, fp16=False).__setitem__("g", 32.5),
        lambda h: _first_rht_node(h, fp16=False).__setitem__("seed", -1),
        lambda h: _first_rht_node(h, fp16=False).__setitem__("rph", -2),
        lambda h: _first_rht_node(h, fp16=False).__setitem__("rph", 1 << 70),
        lambda h: _first_rht_node(h, fp16=False).__setitem__("fp16", 2),
        lambda h: _first_rht_node(h, fp16=False).__setitem__("o", 1),
        lambda h: _first_rht_node(h, fp16=False).__setitem__("s_n", 16),
        lambda h: _first_rht_node(h, fp16=False).__setitem__("s_o", _first_rht_node(h, fp16=False)["o"] + 1),
        lambda h: _first_rht_node(h, fp16=True).__setitem__("s_o", 0),
    ]
    for m_idx, mut in enumerate(mutators, start=10):
        ckm, pm = _write_case(m_idx)
        _rewrite_pfxs_with_tampered_header(pm, mut)
        assert c_store.get_snapshot(ckm, expected_depth=4) is None and not pm.exists()

    assert c_store.disk_corruptions == 2 + len(mutators)


def _first_rht_node(hdr: dict[str, Any], *, fp16: bool) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    _collect_mx_nodes(hdr["snapshot_schema"], nodes)
    for n in nodes:
        if n.get("c") == RHT128_STATETIER_BLOB_CODEC and bool(n.get("fp16", 0)) == fp16:
            return n
    raise AssertionError(f"Expected RHT-128 node with fp16={fp16}")


def test_rht128_round1_safety_buffers_unwritable_cache_subnormal_scalar_65layers_and_spanning_fp16_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression suite for Round-1 findings F1-F9 (buffers, unwritable cache, compute_snr=False, 0-D, FLT_TRUE_MIN, >=65L, spanning FP16)."""
    rng = np.random.default_rng(202607)
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    backends: tuple[sc.CodecBackend, ...] = ("neon", "portable_cpp", "numpy") if is_arm64 else ("portable_cpp", "numpy")

    # --- F1: Read-only & overlapping out* buffers must fail closed with ValueError (zero SIGSEGV / corruption) ---
    arr = rng.standard_normal((2, 4, 128), dtype=np.float32)
    ro_codes = np.zeros(arr.shape, dtype=np.int8)
    ro_codes.setflags(write=False)
    ro_scales = np.zeros((2, 4, 4), dtype=np.uint16)
    ro_scales.setflags(write=False)
    ro_out = np.zeros(arr.shape, dtype=np.float32)
    ro_out.setflags(write=False)

    with pytest.raises(ValueError, match="writeable"):
        sc.rht128_encode(arr, out_codes=ro_codes)
    with pytest.raises(ValueError, match="writeable"):
        sc.rht128_encode(arr, out_scales=ro_scales)

    enc = sc.rht128_encode(arr)
    with pytest.raises(ValueError, match="writeable"):
        sc.rht128_decode(enc.codes_i8, enc.scales_u16, shape=arr.shape, out=ro_out)

    # Overlapping input/output views on encode & decode
    shared_buf = np.zeros((arr.nbytes,), dtype=np.uint8)
    arr_view = shared_buf[: arr.nbytes].view(np.float32).reshape(arr.shape)
    arr_view[...] = arr
    codes_overlap = shared_buf[: arr.size].view(np.int8).reshape(arr.shape)
    scales_overlap = shared_buf[: (arr.size // 32) * 2].view(np.uint16).reshape(2, 4, 4)
    with pytest.raises(ValueError, match="overlap"):
        sc.rht128_encode(arr_view, out_codes=codes_overlap)
    with pytest.raises(ValueError, match="overlap"):
        sc.rht128_encode(arr_view, out_scales=scales_overlap)
    with pytest.raises(ValueError, match="overlap"):
        sc.rht128_encode(arr, out_codes=codes_overlap, out_scales=scales_overlap)

    dec_buf = np.zeros((arr.nbytes,), dtype=np.uint8)
    q_ov = dec_buf[: enc.codes_i8.nbytes].view(np.int8).reshape(arr.shape)
    q_ov[...] = enc.codes_i8
    s_ov = dec_buf[: enc.scales_u16.nbytes].view(np.uint16).reshape(2, 4, 4)
    s_ov[...] = enc.scales_u16
    dst_ov = dec_buf.view(np.float32).reshape(arr.shape)
    with pytest.raises(ValueError, match="overlap"):
        sc.rht128_decode(q_ov, enc.scales_u16, shape=arr.shape, out=dst_ov)
    with pytest.raises(ValueError, match="overlap"):
        sc.rht128_decode(enc.codes_i8, s_ov, shape=arr.shape, out=dst_ov)

    # FP16 & FP32 decode_resting_state read-only, invalid, and overlapping out checks
    pkt_f16 = sc.encode_resting_state(arr, layer_idx=0, layer0_passthrough="fp16")
    assert pkt_f16.mode == "fp16"
    with pytest.raises(ValueError, match="writeable"):
        sc.decode_resting_state(pkt_f16, out=ro_out)
    f16_buf = np.zeros((arr.nbytes,), dtype=np.uint8)
    f16_ov_in = f16_buf[: pkt_f16.raw_payload.nbytes].view(np.uint16).reshape(arr.shape)
    f16_ov_in[...] = pkt_f16.raw_payload
    pkt_f16_ov = sc.RestingStatePacket(
        mode="fp16",
        fp16_passthrough=True,
        shape=arr.shape,
        seed=pkt_f16.seed,
        rows_per_head=pkt_f16.rows_per_head,
        codes_i8=None,
        scales_u16=None,
        raw_payload=f16_ov_in,
        snr_db=pkt_f16.snr_db,
        raw_nbytes=pkt_f16.raw_nbytes,
        compressed_nbytes=pkt_f16.compressed_nbytes,
        fallback_reason="layer0",
        isa=pkt_f16.isa,
    )
    with pytest.raises(ValueError, match="overlap"):
        sc.decode_resting_state(pkt_f16_ov, out=f16_buf.view(np.float32).reshape(arr.shape))

    arr_copy_check = arr.copy()
    pkt_f32 = sc.encode_resting_state(arr_copy_check, layer_idx=0, layer0_passthrough="fp32")
    assert pkt_f32.mode == "fp32"
    # P2-8: mutating caller array after encode must NOT mutate stored FP32 packet!
    arr_copy_check.fill(-999.0)
    assert np.array_equal(sc.decode_resting_state(pkt_f32).view(np.uint32), arr.view(np.uint32))
    with pytest.raises(ValueError, match="writeable"):
        sc.decode_resting_state(pkt_f32, out=ro_out)
    with pytest.raises(ValueError, match="float32"):
        sc.decode_resting_state(pkt_f32, out=np.zeros(arr.shape, dtype=np.float64))
    with pytest.raises(ValueError, match="C-contiguous"):
        sc.decode_resting_state(pkt_f32, out=np.asfortranarray(np.zeros(arr.shape, dtype=np.float32)))
    with pytest.raises(ValueError, match="overlap"):
        sc.decode_resting_state(pkt_f32, out=pkt_f32.raw_payload)

    # --- F2: Unwritable cache_dir gracefully falls back to NumPy & preserves valid .pfxs snapshots ---
    file_blocker = tmp_path / "not_a_dir"
    file_blocker.write_text("blocker", encoding="utf-8")
    isa_b, lib_b = sc.get_state_codec_lib(force_portable=False, force_rebuild=True, cache_dir=file_blocker / "sub")
    assert isa_b == "numpy" and lib_b is None

    ro_dir = tmp_path / "ro_cache_dir"
    ro_dir.mkdir()
    ro_dir.chmod(0o500)
    try:
        isa_ro, lib_ro = sc.get_state_codec_lib(force_portable=False, force_rebuild=True, cache_dir=ro_dir)
        assert isa_ro == "numpy" and lib_ro is None
    finally:
        ro_dir.chmod(0o700)

    # Write a valid RHT-128 .pfxs, then reload with unwritable cache dir: must succeed via NumPy & NOT unlink!
    snap_dir = tmp_path / "pfxs_preserve"
    s_mx = mx.array(rng.standard_normal((1, 4, 32, 128)).astype(np.float32))
    mx.eval(s_mx)  # guard: allow-eval
    store = PrefixDiskStore(
        snap_dir,
        disk_byte_budget=32 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        snapshot_codec="rht128_vint8_g32_fp16",
    )
    toks = list(range(256))
    ck = chain_key(ROOT_KEY, toks)
    assert store.put_snapshot(
        chain_key=ck, depth=4, chunk_tokens=256, tokens=toks, snapshot=(s_mx, s_mx), pin_session=True
    )
    pfxs_path = snap_dir / f"{ck}.pfxs"
    assert pfxs_path.is_file()
    saved_cache = dict(sc._LIB_CACHE)
    try:
        sc._LIB_CACHE.clear()
        with monkeypatch.context() as mp:
            mp.setenv("FAST_SHARED_STATE_CODEC_CACHE_DIR", str(file_blocker / "blocked"))
            reloaded = store.get_snapshot(ck, expected_depth=4, expected_tokens=toks)
            assert reloaded is not None
            assert pfxs_path.is_file()
            assert store.disk_corruptions == 0
            assert _snr_db(np.array(s_mx, dtype=np.float32), np.array(reloaded[1], dtype=np.float32)) >= 45.0
    finally:
        sc._LIB_CACHE.clear()
        sc._LIB_CACHE.update(saved_cache)

    # --- F3: compute_snr=False returns exact NaN across all 3 backends (non-empty AND empty) + single-ptr C ABI ---
    empty_valid = np.empty((0, 4, 128), dtype=np.float32)
    for bk in backends:
        e_ns = sc.rht128_encode(arr, compute_snr=False, backend=bk)
        assert math.isnan(e_ns.snr_db), f"Expected NaN snr_db for compute_snr=False on {bk}, got {e_ns.snr_db}"
        e_emp_ns = sc.rht128_encode(empty_valid, compute_snr=False, backend=bk)
        assert math.isnan(e_emp_ns.snr_db)
        e_emp_s = sc.rht128_encode(empty_valid, compute_snr=True, backend=bk)
        assert math.isinf(e_emp_s.snr_db) and e_emp_s.snr_db > 0
        # P2-9: rht128_decode validates n_threads & backend even when n_rows == 0
        with pytest.raises(TypeError):
            sc.rht128_decode(e_emp_s.codes_i8, e_emp_s.scales_u16, shape=empty_valid.shape, n_threads=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported backend"):
            sc.rht128_decode(e_emp_s.codes_i8, e_emp_s.scales_u16, shape=empty_valid.shape, backend="bogus")  # type: ignore[arg-type]

    # Single-pointer out_sig_energy-only & mixed non-finite FP16 energy parity across NEON and portable C++
    mixed_f16 = np.array([1.0, 2.0, float("inf"), -3.0, 4.0, float("nan"), 65520.0, 0.5], dtype=np.float32)
    sig_vals, err_vals = [], []
    for fp_mode in ([False, True] if is_arm64 else [True]):
        _, lib = sc.get_state_codec_lib(force_portable=fp_mode)
        assert lib is not None
        out_u16 = np.empty_like(mixed_f16, dtype=np.uint16)
        c_sig, c_err, c_nf = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
        assert (
            lib.state_codec_fp16_encode(
                mixed_f16.ctypes.data,
                out_u16.ctypes.data,
                ctypes.c_int64(mixed_f16.size),
                1,
                ctypes.byref(c_sig),
                ctypes.byref(c_err),
                ctypes.byref(c_nf),
            )
            == 0
        )
        assert c_nf.value == 1 and math.isfinite(c_sig.value) and math.isfinite(c_err.value)
        sig_vals.append(c_sig.value)
        err_vals.append(c_err.value)
        # out_sig_energy only (out_err_energy == None) still computes sig_energy
        c_sig_only = ctypes.c_double(0.0)
        q_tmp = np.empty(arr.shape, dtype=np.int8)
        s_tmp = np.empty((2, 4, 4), dtype=np.uint16)
        assert (
            lib.state_codec_rht128_encode(
                arr.ctypes.data,
                q_tmp.ctypes.data,
                s_tmp.ctypes.data,
                ctypes.c_int64(arr.size // 128),
                ctypes.c_int64(4),
                ctypes.c_uint64(sc.RHT128_DEFAULT_SEED),
                1,
                ctypes.byref(c_sig_only),
                None,
                None,
            )
            == 0
        )
        assert c_sig_only.value > 0.0
    if len(sig_vals) == 2:
        assert sig_vals[0] == pytest.approx(sig_vals[1], rel=1e-12)
        assert err_vals[0] == pytest.approx(err_vals[1], rel=1e-12)

    # --- F4: 0-D scalar preservation across encode_resting_state / decode / wire pack/unpack ---
    scalar = np.float32(3.25)
    with pytest.raises(ValueError, match="scalar shape"):
        sc.rht128_encode(scalar)
    pkt_sc = sc.encode_resting_state(scalar, layer_idx=1)
    assert pkt_sc.mode == "fp32" and pkt_sc.shape == () and pkt_sc.fallback_reason == "shape_ineligible"
    dec_sc = sc.decode_resting_state(pkt_sc)
    assert dec_sc.shape == () and float(dec_sc) == 3.25
    wire_sc = sc.pack_resting_state_bytes(pkt_sc)
    unp_sc = sc.unpack_resting_state_bytes(wire_sc)
    assert unp_sc.shape == () and float(sc.decode_resting_state(unp_sc)) == 3.25

    # --- F5: FLT_TRUE_MIN subnormal underflow must NOT return bogus +inf SNR; falls back bit-exact to FP32 ---
    flt_true_min = np.nextafter(np.float32(0.0), np.float32(1.0))
    sub_arr = np.zeros((1, 2, 32, 128), dtype=np.float32)
    sub_arr[0, 0, 3, 5] = flt_true_min
    neg_zero_arr = np.full((1, 2, 32, 128), np.float32(-0.0), dtype=np.float32)
    for bk in backends:
        e_sub = sc.rht128_encode(sub_arr, backend=bk)
        assert e_sub.has_nonfinite is True, f"Expected subnormal underflow flag on {bk}"
        assert e_sub.snr_db == float("-inf")
        p_sub = sc.encode_resting_state(sub_arr, layer_idx=2, backend=bk)
        assert p_sub.mode == "fp32", f"Expected FP32 fallback on FLT_TRUE_MIN ({bk}), got {p_sub.mode}"
        assert np.array_equal(sc.decode_resting_state(p_sub, backend=bk).view(np.uint32), sub_arr.view(np.uint32))
        # All -0.0f must NOT trigger false underflow
        e_nz = sc.rht128_encode(neg_zero_arr, backend=bk)
        assert e_nz.has_nonfinite is False and math.isinf(e_nz.snr_db) and e_nz.snr_db > 0

    # --- F7 & Spanning FP16 passthrough: >= 66 layers (bit 65 > 2^64!) + spanning > 64 KiB FP16 Layer 0 ---
    # Construct deterministic Layer 65 whose RHT-128 SNR is ~33 dB (< 45 dB) while FP16 SNR is ~73 dB (>= 45 dB)!
    l65_seed = sc.derive_layer_seed(sc.RHT128_DEFAULT_SEED, 65)
    y_adv = np.full((1, 1, 32, 128), np.float32(0.5), dtype=np.float32)
    y_adv[:, :, :, 0::32] = np.float32(127.0)  # Group scale = 1.0 -> 31 elements of 0.5 round to 0 -> ~33.2 dB SNR!
    s65 = sc.rht128_signs(l65_seed, 0)
    l65_np = (sc._fwht128_numpy_exact(y_adv) * np.float32(sc.RHT128_INV_SQRT128)) * s65[None, :]
    l65_np = l65_np.reshape(1, 1, 32, 128).astype(np.float32)

    # Layer 0 = (1, 8, 128, 128) FP32 (512 KiB raw -> 256 KiB FP16 > 64 KiB io_chunk_bytes -> exercises spanning FP16 decode!)
    l0_big = mx.array(rng.standard_normal((1, 8, 128, 128)).astype(np.float32))
    mid_layers = [mx.array(rng.standard_normal((1, 1, 32, 128)).astype(np.float32)) for _ in range(64)]
    l65_mx = mx.array(l65_np, dtype=mx.float32)
    layers_66 = (l0_big, *mid_layers, l65_mx)
    mx.eval(*layers_66)  # guard: allow-eval

    store_66 = PrefixDiskStore(
        tmp_path / "layers66",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=4 * PAGE_ALIGN,  # 64 KiB windows -> forces spanning FP16 passthrough decode on Layer 0!
        snapshot_codec="rht128_vint8_g32_fp16",
    )
    toks66 = list(range(6600, 6856))
    ck66 = chain_key(ROOT_KEY, toks66)
    assert store_66.put_snapshot(
        chain_key=ck66, depth=4, chunk_tokens=256, tokens=toks66, snapshot=layers_66, pin_session=True
    )
    hdr66 = _read_pfx_header_json(tmp_path / "layers66" / f"{ck66}.pfxs")
    assert hdr66["rht128_fp16_passthrough_layers"] == [0, 65]
    assert hdr66["rht128_fp16_passthrough_mask"] == hex((1 << 0) | (1 << 65))
    dec66 = store_66.get_snapshot(ck66, expected_depth=4, expected_tokens=toks66)
    assert dec66 is not None and len(dec66) == 66
    assert _snr_db(np.array(l0_big, dtype=np.float32), np.array(dec66[0], dtype=np.float32)) >= 70.0
    assert _snr_db(l65_np, np.array(dec66[65], dtype=np.float32)) >= 70.0
    assert store_66.statetier_fp16_passthrough_tensors == 2
    assert store_66.statetier_fp16_passthrough_decoded_tensors == 2

    # --- P2-9: RHT1 wire framing int64 bounds ---
    bad_rph_pkt = sc.RestingStatePacket(
        mode="fp32",
        fp16_passthrough=False,
        shape=(1,),
        seed=0,
        rows_per_head=(1 << 63),
        codes_i8=None,
        scales_u16=None,
        raw_payload=np.zeros((1,), dtype=np.float32),
        snr_db=float("inf"),
        raw_nbytes=4,
        compressed_nbytes=4,
        fallback_reason="",
        isa="numpy",
    )
    with pytest.raises(ValueError, match="rows_per_head"):
        sc.pack_resting_state_bytes(bad_rph_pkt)
    bad_dim_wire = struct.pack(
        sc._WIRE_HDR_FMT,
        sc.RHT128_WIRE_MAGIC,
        sc.RHT128_WIRE_VERSION,
        sc.RHT128_FLAG_FP32_PASSTHROUGH,
        1,
        0,
        0,
        0,
    ) + struct.pack("<Q", 1 << 63)
    with pytest.raises(ValueError, match="int64 max"):
        sc.unpack_resting_state_bytes(bad_dim_wire)


def test_rht128_round2_fp16_bounds_pack_empty_noncontig_home_and_bytearray_cleanup_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression suite for Round-2 findings (FP16 bounds/dtype, empty/non-contig pack, bad HOME/CDLL, bytearray cleanup, fp32 decode guards)."""
    rng = np.random.default_rng(202609)
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    backends: tuple[sc.CodecBackend, ...] = ("neon", "portable_cpp", "numpy") if is_arm64 else ("portable_cpp", "numpy")

    def _make_pkt(mode: sc.PacketMode, shape: tuple[int, ...], *, raw: Any = None, q: Any = None, s: Any = None) -> sc.RestingStatePacket:
        return sc.RestingStatePacket(
            mode=mode,
            fp16_passthrough=(mode == "fp16"),
            shape=shape,
            seed=sc.RHT128_DEFAULT_SEED,
            rows_per_head=0,
            codes_i8=q,
            scales_u16=s,
            raw_payload=raw,
            snr_db=float("nan"),
            raw_nbytes=0,
            compressed_nbytes=0,
            fallback_reason="",
            isa="test",
        )

    # --- P1-1: _fp16_decode_fast shape/size/dtype validation (prevents heap OOB write & uninit read) ---
    for bk in backends:
        # Oversized payload vs small shape (would heap-overflow dst without size check!)
        with pytest.raises(ValueError, match="mismatch"):
            sc.decode_resting_state(_make_pkt("fp16", (4,), raw=np.zeros((1024,), dtype=np.uint16)), backend=bk)
        # Undersized / empty payload vs non-empty shape (would return uninitialized dst!)
        with pytest.raises(ValueError, match="mismatch"):
            sc.decode_resting_state(_make_pkt("fp16", (4,), raw=np.zeros((2,), dtype=np.uint16)), backend=bk)
        with pytest.raises(ValueError, match="mismatch"):
            sc.decode_resting_state(_make_pkt("fp16", (4,), raw=np.zeros((0,), dtype=np.uint16)), backend=bk)
        # Negative & bool dimensions
        with pytest.raises(ValueError, match="Invalid target shape"):
            sc.decode_resting_state(_make_pkt("fp16", (-1, 4), raw=np.zeros((4,), dtype=np.uint16)), backend=bk)
        with pytest.raises(ValueError, match="Invalid target shape"):
            sc.decode_resting_state(_make_pkt("fp16", (True, 4), raw=np.zeros((4,), dtype=np.uint16)), backend=bk)  # type: ignore[arg-type]
        # Invalid dtype (float32 passed as fp16 payload)
        with pytest.raises(ValueError, match="uint16 or float16"):
            sc.decode_resting_state(_make_pkt("fp16", (4,), raw=np.ones((4,), dtype=np.float32)), backend=bk)
        # Valid float16-typed payload decodes accurately (viewed as uint16, NOT cast via astype(uint16)!)
        f16_vals = np.array([0.25, -1.5, 3.75, 0.0], dtype=np.float16)
        dec_f16 = sc.decode_resting_state(_make_pkt("fp16", (4,), raw=f16_vals), backend=bk)
        assert np.array_equal(dec_f16, f16_vals.astype(np.float32))
        # Valid 0-element FP16 array
        dec_emp_f16 = sc.decode_resting_state(_make_pkt("fp16", (0, 4, 128), raw=np.empty((0, 4, 128), dtype=np.uint16)), backend=bk)
        assert dec_emp_f16.shape == (0, 4, 128) and dec_emp_f16.dtype == np.float32

    # --- P1-2: pack_resting_state_bytes handles 0-length dims, non-C-contiguous arrays, float16 payloads, and validates sizes ---
    # 1. Empty 0-length dimension packets across all 3 modes
    p_emp_f32 = sc.encode_resting_state(np.empty((0, 4, 128), dtype=np.float32), layer_idx=1)
    p_emp_f16 = _make_pkt("fp16", (0, 4, 128), raw=np.empty((0, 4, 128), dtype=np.uint16))
    p_emp_rht = _make_pkt(
        sc.RHT128_CODEC_NAME,
        (0, 4, 128),
        q=np.empty((0, 4, 128), dtype=np.int8),
        s=np.empty((0, 4, 4), dtype=np.uint16),
    )
    for pkt in (p_emp_f32, p_emp_f16, p_emp_rht):
        wire = sc.pack_resting_state_bytes(pkt)
        unp = sc.unpack_resting_state_bytes(wire)
        assert unp.mode == pkt.mode and unp.shape == (0, 4, 128)
        dec = sc.decode_resting_state(unp)
        assert dec.shape == (0, 4, 128) and dec.dtype == np.float32

    # 2. Non-C-contiguous (Fortran-ordered) & float16-typed payloads pack/unpack bit-exact
    arr = rng.standard_normal((2, 4, 128), dtype=np.float32)
    enc = sc.rht128_encode(arr)
    p_nc_rht = _make_pkt(
        sc.RHT128_CODEC_NAME,
        arr.shape,
        q=np.asfortranarray(enc.codes_i8),
        s=np.asfortranarray(enc.scales_u16.view(np.float16)),
    )
    unp_nc_rht = sc.unpack_resting_state_bytes(sc.pack_resting_state_bytes(p_nc_rht))
    assert np.array_equal(unp_nc_rht.codes_i8, enc.codes_i8)
    assert np.array_equal(unp_nc_rht.scales_u16, enc.scales_u16)

    f16_nc = np.asfortranarray(arr.astype(np.float16))
    p_nc_f16 = _make_pkt("fp16", arr.shape, raw=f16_nc)
    unp_nc_f16 = sc.unpack_resting_state_bytes(sc.pack_resting_state_bytes(p_nc_f16))
    assert np.array_equal(sc.decode_resting_state(unp_nc_f16), f16_nc.astype(np.float32))

    f32_nc = np.asfortranarray(arr)
    p_nc_f32 = _make_pkt("fp32", arr.shape, raw=f32_nc)
    unp_nc_f32 = sc.unpack_resting_state_bytes(sc.pack_resting_state_bytes(p_nc_f32))
    assert np.array_equal(sc.decode_resting_state(unp_nc_f32).view(np.uint32), arr.view(np.uint32))

    # 3. Mismatched element counts rejected fail-closed at pack time
    with pytest.raises(ValueError, match="mismatch"):
        sc.pack_resting_state_bytes(_make_pkt("fp16", (4,), raw=np.zeros((8,), dtype=np.uint16)))
    with pytest.raises(ValueError, match="mismatch"):
        sc.pack_resting_state_bytes(_make_pkt("fp32", (4,), raw=np.zeros((2,), dtype=np.float32)))
    with pytest.raises(ValueError, match="mismatch"):
        sc.pack_resting_state_bytes(
            _make_pkt(
                sc.RHT128_CODEC_NAME,
                (1, 128),
                q=np.zeros((2, 128), dtype=np.int8),
                s=np.zeros((1, 4), dtype=np.uint16),
            )
        )

    # --- P1-3: Unresolvable ~user / bad HOME & symbol-missing dylib cleanly fall back to NumPy ---
    isa_u, lib_u = sc.get_state_codec_lib(
        force_portable=False,
        force_rebuild=True,
        cache_dir="~nonexistent_user_rht128_guard_xyz/cache",
    )
    assert isa_u == "numpy" and lib_u is None

    # Verify PrefixDiskStore preserves valid .pfxs even when FAST_SHARED_STATE_CODEC_CACHE_DIR has unresolvable ~user!
    snap_dir = tmp_path / "pfxs_bad_home"
    s_mx = mx.array(rng.standard_normal((1, 4, 32, 128)).astype(np.float32))
    mx.eval(s_mx)  # guard: allow-eval
    store = PrefixDiskStore(
        snap_dir,
        disk_byte_budget=32 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        snapshot_codec="rht128_vint8_g32_fp16",
    )
    toks = list(range(256))
    ck = chain_key(ROOT_KEY, toks)
    assert store.put_snapshot(
        chain_key=ck, depth=4, chunk_tokens=256, tokens=toks, snapshot=(s_mx, s_mx), pin_session=True
    )
    pfxs_path = snap_dir / f"{ck}.pfxs"
    saved_cache = dict(sc._LIB_CACHE)
    try:
        sc._LIB_CACHE.clear()
        with monkeypatch.context() as mp:
            mp.setenv("FAST_SHARED_STATE_CODEC_CACHE_DIR", "~nonexistent_user_rht128_guard_xyz/cache")
            reloaded = store.get_snapshot(ck, expected_depth=4, expected_tokens=toks)
            assert reloaded is not None and pfxs_path.is_file() and store.disk_corruptions == 0
            assert _snr_db(np.array(s_mx, dtype=np.float32), np.array(reloaded[1], dtype=np.float32)) >= 45.0
    finally:
        sc._LIB_CACHE.clear()
        sc._LIB_CACHE.update(saved_cache)

    # Symbol-missing shared library (AttributeError in _bind_state_codec_lib) falls back cleanly to NumPy.
    # Compile into a fresh directory never previously dlopen'd (macOS dyld caches loaded images by path).
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if cxx is not None:
        sym_cache = tmp_path / "missing_sym_probe"
        sym_cache.mkdir()
        isa_ok, _ = sc.get_state_codec_lib(force_portable=True, force_rebuild=True, cache_dir=sym_cache)
        assert isa_ok == "portable_cpp"
        libs = [p for p in sym_cache.iterdir() if p.suffix in (".dylib", ".so")]
        assert len(libs) == 1
        sc._LIB_CACHE.pop((str(sym_cache.resolve()), True), None)

        sym_cache_fresh = tmp_path / "missing_sym_fresh"
        sym_cache_fresh.mkdir()
        empty_cpp = tmp_path / "empty.cpp"
        empty_cpp.write_text('extern "C" int dummy_unrelated_sym() { return 0; }\n', encoding="utf-8")
        subprocess.run([cxx, "-shared", "-fPIC", str(empty_cpp), "-o", str(sym_cache_fresh / libs[0].name)], check=True)
        isa_bad, lib_bad = sc.get_state_codec_lib(force_portable=True, force_rebuild=False, cache_dir=sym_cache_fresh)
        assert isa_bad == "numpy" and lib_bad is None
        sc._LIB_CACHE.pop((str(sym_cache_fresh.resolve()), True), None)

    # --- P2-4: unpack_resting_state_bytes releases payload_mv before mv.release() on error (bytearray.clear() safe!) ---
    bad_f32_ba = bytearray(
        struct.pack(
            sc._WIRE_HDR_FMT,
            sc.RHT128_WIRE_MAGIC,
            sc.RHT128_WIRE_VERSION,
            sc.RHT128_FLAG_FP32_PASSTHROUGH,
            1,
            0,
            0,
            8,  # payload_len == 8 matches buffer length, but shape=(4,) expects 16 bytes -> fails AFTER payload_mv slice!
        )
        + struct.pack("<Q", 4)
        + b"\x00" * 8
    )
    with pytest.raises(ValueError, match="FP32 payload size mismatch"):
        sc.unpack_resting_state_bytes(bad_f32_ba)
    bad_f32_ba.clear()  # Must NOT raise BufferError: Existing exports of data!
    assert len(bad_f32_ba) == 0

    # --- P2-5: decode_resting_state(mode == "fp32") validates backend & negative/mismatched shapes consistently ---
    pkt_f32_ok = sc.encode_resting_state(arr, layer_idx=0, layer0_passthrough="fp32")
    with pytest.raises(ValueError, match="Unsupported backend"):
        sc.decode_resting_state(pkt_f32_ok, backend="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid target shape"):
        sc.decode_resting_state(_make_pkt("fp32", (-1, 4), raw=np.zeros((4,), dtype=np.float32)))
    with pytest.raises(ValueError, match="Invalid target shape"):
        sc.decode_resting_state(_make_pkt("fp32", (True,), raw=np.zeros((1,), dtype=np.float32)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mismatch"):
        sc.decode_resting_state(_make_pkt("fp32", (8,), raw=np.zeros((4,), dtype=np.float32)))


