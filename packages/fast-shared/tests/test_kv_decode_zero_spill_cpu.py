"""CPU structural/occupancy guards and Metal GPU parity matrix for zero-spill FlashDecoding (`fs-700o`)."""

from __future__ import annotations

import math
import re

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import _kv_decode_metal as kvd
from fast_shared.kv_quant import QuantizedKVCache, fused_quantized_sdpa


_TG_DECL_RE = re.compile(r"threadgroup\s+(float|half2|half|uint|int)\s+\w+\[(\d+)\];")
_TYPE_BYTES = {"float": 4, "half2": 4, "half": 2, "uint": 4, "int": 4}


def _static_tg_sram_bytes(source: str) -> int:
    total = 0
    for ty, count in _TG_DECL_RE.findall(source):
        total += _TYPE_BYTES[ty] * int(count)
    return total


def _fp32_sdpa_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float,
    causal: bool = False,
    row_starts: list[int] | None = None,
    row_ends: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP32 GQA attention reference returning `(out, lse_log2)`."""
    b, h_q, s_len, d = q.shape
    h_kv = k.shape[1]
    l_len = k.shape[2]
    gqa = h_q // h_kv
    if k.shape[0] == 1 and b > 1:
        k = np.broadcast_to(k, (b, h_kv, l_len, d))
        v = np.broadcast_to(v, (b, h_kv, l_len, d))
    k_rep = np.repeat(k, gqa, axis=1).astype(np.float32)
    v_rep = np.repeat(v, gqa, axis=1).astype(np.float32)
    scores = np.einsum("bhsd,bhld->bhsl", q.astype(np.float32), k_rep) * float(scale)

    out = np.zeros((b, h_q, s_len, d), dtype=np.float32)
    lse_log2 = np.full((b, h_q, s_len, 1), -1e38, dtype=np.float32)
    log2e = math.log2(math.e)
    for bi in range(b):
        rs = 0 if row_starts is None else min(row_starts[bi], l_len)
        re_b = l_len if row_ends is None else min(row_ends[bi], l_len)
        rs = min(rs, re_b)
        for sq in range(s_len):
            if causal and s_len > 1:
                ve = (re_b - s_len + sq + 1) if re_b > s_len else min(re_b, sq + 1)
                ve = max(rs, ve)
            else:
                ve = re_b
            if ve <= rs:
                continue
            sc = scores[bi, :, sq, rs:ve] * log2e
            m = sc.max(axis=-1, keepdims=True)
            p = np.exp2(sc - m)
            l_sum = p.sum(axis=-1, keepdims=True)
            lse_log2[bi, :, sq, :] = m + np.log2(l_sum)
            out[bi, :, sq, :] = np.einsum("hl,hld->hd", p / l_sum, v_rep[bi, :, rs:ve, :])
    return out, lse_log2


def test_kv_decode_zero_spill_source_invariants_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero stack-spilling C-arrays, TG-SRAM ceilings, Phase-Reload, Transpose-Fold, and uchar4 Q8."""
    captured: list[tuple[str, str]] = []

    def _capture(*, name: str, source: str, **kwargs: object) -> str:
        del kwargs
        captured.append((name, source))
        return name

    monkeypatch.setattr(mx.fast, "metal_kernel", _capture)
    kvd._build_flash_decode_d256_kernel.cache_clear()
    kvd._build_flash_decode_d128_2tok_kernel.cache_clear()
    kvd._build_splitk_reduce_exp2_kernel.cache_clear()

    try:
        for d in (256, 128):
            for gt in (4, 3, 2, 1):
                for kb, vb in ((4, 4), (8, 8), (4, 3), (8, 4), (4, 8)):
                    for s_len in (1, 2, 3, 4):
                        sg_q, sg_t, bt = kvd._resolve_sg_and_block(
                            head_dim=d, gqa_tile=gt, s_len=s_len, num_sg=None, block_t=None, v_bits=vb
                        )
                        for sh, rg, do, lse in ((False, False, False, False), (True, True, True, True)):
                            captured.clear()
                            if d == 256:
                                kvd._build_flash_decode_d256_kernel(kb, vb, gt, sg_q, sg_t, bt, sh, rg, do, lse)
                            else:
                                kvd._build_flash_decode_d128_2tok_kernel(kb, vb, gt, sg_q, sg_t, sh, rg, do, lse)
                            name, src = captured[-1]
                            # Zero stack-spilling C-arrays and zero raw device pointer casts
                            assert "float w_sg[" not in src, f"C-array w_sg in {name}"
                            assert "const device " not in src, f"Raw device cast in {name}"
                            assert "simd_shuffle(p_loc_" not in src, f"Divergent shuffle in {name}"
                            if sg_t > 1:
                                assert "float m_all = -INFINITY;" in src, f"Missing -INFINITY init in {name}"
                            if "threadgroup float sh_ab[" in src:
                                assert "simd_broadcast((lane == 0u) ? sh_ml[" in src, f"WAR race risk on sh_ml in {name}"
                                assert "simd_broadcast((lane == 0u) ? sh_ab[" in src, f"WAR race risk on sh_ab in {name}"
                                # Before the epilogue barrier, every sh_ml/sh_ab access (init, main loop, sink+hot) must be lane-0-only
                                epilogue_marker = (
                                    "    threadgroup_barrier(mem_flags::mem_threadgroup);"
                                    if sg_t > 1
                                    else "    simdgroup_barrier(mem_flags::mem_threadgroup);"
                                )
                                loop_body, post_loop = src.split(
                                    "    const uint split_id = threadgroup_position_in_grid.y;", 1
                                )
                                pre_epilogue = loop_body + post_loop.split(epilogue_marker, 1)[0]
                                in_lane0_init = False
                                for line in pre_epilogue.splitlines():
                                    s_line = line.strip()
                                    if s_line.startswith("if (lane == 0u) {") and not s_line.endswith("}"):
                                        in_lane0_init = True
                                    if "sh_ml[" in s_line or "sh_ab[" in s_line:
                                        ok = (
                                            s_line.startswith("threadgroup float ")
                                            or "(lane == 0u) ? sh_ml[" in s_line
                                            or "(lane == 0u) ? sh_ab[" in s_line
                                            or s_line.startswith("if (lane == 0u)")
                                            or in_lane0_init
                                        )
                                        assert ok, f"Unguarded sh_ml/sh_ab access in {name}: {s_line}"
                                    if in_lane0_init and s_line == "}" and line.startswith("    }"):
                                        in_lane0_init = False

                            tg_bytes = _static_tg_sram_bytes(src)
                            est_bytes = kvd._estimate_tg_sram_bytes(
                                head_dim=d, gqa_tile=gt, v_bits=vb, sg_q=sg_q, sg_t=sg_t
                            )
                            assert tg_bytes == est_bytes, f"TG-SRAM estimator mismatch in {name}: {est_bytes} != {tg_bytes}"
                            assert tg_bytes <= 32768, f"TG-SRAM {tg_bytes}B > 32 KiB in {name}"
                            if gt == 4 and sg_q == 1:
                                assert tg_bytes < 16384, f"Hot gt=4 TG-SRAM {tg_bytes}B >= 16 KiB in {name}"
                            if gt >= 2:
                                assert "threadgroup half2 sh_q[" in src, f"Missing half2 sh_q in {name}"
                                assert "threadgroup float sh_qsum[" in src, f"Missing sh_qsum in {name}"
                            if d == 128 and gt == 4:
                                assert "quad_broadcast(" in src, f"Missing transpose-fold quad_broadcast in {name}"
                                assert "threadgroup float sh_o_acc[" in src
                                assert tg_bytes <= 10240 if sg_q == 1 else tg_bytes <= 16384
                            if d == 256 and gt == 4 and sg_q == 1:
                                assert "threadgroup float sh_o_acc[" in src
                                assert tg_bytes == 15104, f"Unexpected D=256 gt=4 sq=1 TG-SRAM {tg_bytes}B"
                            if kb == 8 or vb == 8:
                                assert "as_type<uchar4>" in src, f"Missing zero-shift uchar4 Q8 unpack in {name}"

        for d in (128, 256):
            for sp in (2, 4, 8, 16, 32, 64):
                for lse in (False, True):
                    captured.clear()
                    kvd._build_splitk_reduce_exp2_kernel(d, sp, lse)
                    name, src = captured[-1]
                    assert "float w_s[" not in src, f"C-array w_s in {name}"
                    assert "float acc[" not in src, f"C-array acc in {name}"
                    assert "float m_all = -INFINITY;" in src, f"Missing -INFINITY init in {name}"
                    assert "acc_0" in src
    finally:
        kvd._build_flash_decode_d256_kernel.cache_clear()
        kvd._build_flash_decode_d128_2tok_kernel.cache_clear()
        kvd._build_splitk_reduce_exp2_kernel.cache_clear()


def test_kv_decode_resolve_sg_and_splits_cpu() -> None:
    """Verify `_resolve_sg_and_block` TG-SRAM safety cap and `_choose_num_splits` occupancy targets."""
    # Default sg & block_t selections
    assert kvd._resolve_sg_and_block(head_dim=256, gqa_tile=4, s_len=1, num_sg=None, block_t=None) == (1, 4, 32)
    assert kvd._resolve_sg_and_block(head_dim=256, gqa_tile=3, s_len=1, num_sg=None, block_t=None) == (1, 4, 32)
    assert kvd._resolve_sg_and_block(head_dim=256, gqa_tile=2, s_len=1, num_sg=None, block_t=None) == (1, 8, 16)
    assert kvd._resolve_sg_and_block(head_dim=256, gqa_tile=1, s_len=1, num_sg=None, block_t=None) == (1, 8, 16)
    assert kvd._resolve_sg_and_block(head_dim=128, gqa_tile=4, s_len=1, num_sg=None, block_t=None) == (1, 4, 32)
    assert kvd._resolve_sg_and_block(head_dim=128, gqa_tile=2, s_len=1, num_sg=None, block_t=None) == (1, 8, 32)

    # Explicit num_sg overrides never exceed 32 KiB TG-SRAM or 1024 threads/TG across ALL (D, gt, v_bits, s_len)
    for d in (128, 256):
        for gt in (1, 2, 3, 4):
            for vb in (3, 4, 8):
                for s_len in (1, 2, 3, 4, 5, 8):
                    for req_sg in (8, 16, 32, 64):
                        sg_q, sg_t, _ = kvd._resolve_sg_and_block(
                            head_dim=d, gqa_tile=gt, s_len=s_len, num_sg=req_sg, block_t=None, v_bits=vb
                        )
                        assert sg_q * sg_t <= 32, f"threads/TG > 1024: d={d} gt={gt} sq={sg_q} st={sg_t}"
                        tg_b = kvd._estimate_tg_sram_bytes(
                            head_dim=d, gqa_tile=gt, v_bits=vb, sg_q=sg_q, sg_t=sg_t
                        )
                        assert tg_b <= 32768, f"d={d} gt={gt} vb={vb} s={s_len} req={req_sg} TG={tg_b}B > 32 KiB"

    # Invalid explicit block_t (including bool, np.bool_, float, str) on D=256 raises ValueError
    for bad_bt in (-1, 0, 3, 6, 24, 64, True, False, np.bool_(True), np.bool_(False), 1.5, "16"):
        with pytest.raises(ValueError, match="block_t"):
            kvd._resolve_sg_and_block(head_dim=256, gqa_tile=4, s_len=1, num_sg=None, block_t=bad_bt)  # type: ignore[arg-type]

    # bool / np.bool_ / non-int rejected for num_sg and num_splits as well
    for bad_int in (True, False, np.bool_(True), np.bool_(False), 2.5, "4"):
        with pytest.raises(ValueError, match="num_sg"):
            kvd._resolve_sg_and_block(head_dim=256, gqa_tile=4, s_len=1, num_sg=bad_int, block_t=None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="num_splits"):
            kvd._require_int_param(bad_int, "num_splits")

    # Low-B long-context Split-K occupancy targets for num_sg=4
    assert kvd._choose_num_splits(1, 4, 1, 128, n_gqa_tiles=1, head_dim=256, num_sg=4, block_t=32) == 1
    assert kvd._choose_num_splits(1, 4, 1, 4096, n_gqa_tiles=1, head_dim=256, num_sg=4, block_t=32) == 32
    assert kvd._choose_num_splits(1, 4, 1, 16384, n_gqa_tiles=1, head_dim=256, num_sg=4, block_t=32) == 64
    assert kvd._choose_num_splits(1, 4, 1, 65536, n_gqa_tiles=1, head_dim=256, num_sg=4, block_t=32) == 64

    assert kvd._choose_num_splits(1, 4, 1, 4096, n_gqa_tiles=2, head_dim=128, num_sg=4, block_t=32) == 16
    assert kvd._choose_num_splits(1, 4, 1, 16384, n_gqa_tiles=2, head_dim=128, num_sg=4, block_t=32) == 32
    assert kvd._choose_num_splits(1, 4, 1, 65536, n_gqa_tiles=2, head_dim=128, num_sg=4, block_t=32) == 32

    # Batched D=128 preserves B=4 -> sp=2 and B>=8 -> direct sp=1 epilogue for both num_sg=4 and num_sg=8
    for n_sg in (4, 8):
        assert kvd._choose_num_splits(4, 4, 1, 4096, n_gqa_tiles=2, head_dim=128, num_sg=n_sg, block_t=32) == 2
        assert kvd._choose_num_splits(8, 4, 1, 4096, n_gqa_tiles=2, head_dim=128, num_sg=n_sg, block_t=32) == 1
        assert kvd._choose_num_splits(16, 4, 1, 4096, n_gqa_tiles=2, head_dim=128, num_sg=n_sg, block_t=32) == 1


def test_kv_decode_stage1_lse_cache_dedup_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Stage-1 Split-K (`sp > 1`) always passes `return_lse=False` to avoid duplicate JIT compiles."""
    seen_stage1: list[bool] = []

    def _fake_d256(*args: object) -> object:
        seen_stage1.append(bool(args[9]))
        return lambda **kw: [mx.zeros(s, dtype=dt) for s, dt in zip(kw["output_shapes"], kw["output_dtypes"])]

    def _fake_d128(*args: object) -> object:
        seen_stage1.append(bool(args[8]))
        return lambda **kw: [mx.zeros(s, dtype=dt) for s, dt in zip(kw["output_shapes"], kw["output_dtypes"])]

    def _fake_red(*args: object) -> object:
        del args
        return lambda **kw: [mx.zeros(s, dtype=dt) for s, dt in zip(kw["output_shapes"], kw["output_dtypes"])]

    monkeypatch.setattr(kvd, "_build_flash_decode_d256_kernel", _fake_d256)
    monkeypatch.setattr(kvd, "_build_flash_decode_d128_2tok_kernel", _fake_d128)
    monkeypatch.setattr(kvd, "_build_splitk_reduce_exp2_kernel", _fake_red)

    with mx.stream(mx.cpu):
        for d, h_q, h_kv in ((256, 16, 4), (128, 32, 4)):
            q = mx.zeros((1, h_q, 1, d), dtype=mx.float16)
            kw = mx.zeros((1, h_kv, 128, d // 8), dtype=mx.uint32)
            ks = mx.zeros((1, h_kv, 128, d // 64), dtype=mx.float16)
            seen_stage1.clear()
            kvd.flash_decode_quant_gqa_metal(q, (kw, ks, ks), (kw, ks, ks), scale=0.1, return_lse=True, num_splits=4)
            kvd.flash_decode_quant_gqa_metal(q, (kw, ks, ks), (kw, ks, ks), scale=0.1, return_lse=True, num_splits=1)
            assert seen_stage1 == [False, True], f"d={d} seen_stage1={seen_stage1}"


def test_kv_decode_d64_d512_fallback_parity_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `D in {64, 512}` cleanly bypass Metal decode and match FP32 SDPA via `fused_quantized_sdpa`."""
    with mx.stream(mx.cpu):
        rng = np.random.default_rng(7000)
        for d in (64, 512):
            for bits in (4, 8):
                b, h_q, h_kv, l_len = 1, 8, 2, 137
                scale = 1.0 / math.sqrt(d)
                q = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.5).astype(np.float32), dtype=mx.float16)
                k = mx.array((rng.standard_normal((b, h_kv, l_len, d)) * 0.5).astype(np.float32), dtype=mx.float16)
                v = mx.array((rng.standard_normal((b, h_kv, l_len, d)) * 0.5).astype(np.float32), dtype=mx.float16)
                qk = mx.quantize(k, group_size=64, bits=bits)
                qv = mx.quantize(v, group_size=64, bits=bits)

                monkeypatch.setattr(mx.metal, "is_available", lambda: True)
                monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.DeviceType.gpu, 0))
                assert not kvd.can_use_flash_decode_quant_gqa_metal(q, qk, qv, k_bits=bits, v_bits=bits)
                monkeypatch.undo()

                out = fused_quantized_sdpa(q, qk, qv, scale=scale, k_bits=bits, v_bits=bits)
                k_dq = mx.dequantize(*qk, group_size=64, bits=bits, dtype=mx.float32)  # guard: allow-fp32
                v_dq = mx.dequantize(*qv, group_size=64, bits=bits, dtype=mx.float32)  # guard: allow-fp32
                mx.eval(out, k_dq, v_dq)
                ref, _ = _fp32_sdpa_ref(
                    np.asarray(q.astype(mx.float32)),  # guard: allow-fp32
                    np.asarray(k_dq),
                    np.asarray(v_dq),
                    scale=scale,
                )
                got = np.asarray(out.astype(mx.float32))  # guard: allow-fp32
                assert np.all(np.isfinite(got))
                assert float(np.max(np.abs(got - ref))) <= 2e-3


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Metal GPU required for zero-spill FlashDecoding parity suite",
)
@pytest.mark.parametrize(
    "d,gqa,s_len,l_len,k_bits,v_bits,with_window,causal,sp_override",
    [
        # All gqa_tile in {1, 2, 3, 4} and gqa=8 on D=256 and D=128
        (256, 1, 1, 257, 4, 4, False, False, None),
        (256, 2, 1, 257, 4, 3, True, False, None),
        (256, 2, 3, 193, 8, 8, True, True, 1),
        (256, 3, 1, 257, 4, 4, True, False, None),
        (256, 4, 1, 1, 4, 4, False, False, 1),
        (256, 4, 1, 31, 8, 8, False, False, None),
        (256, 4, 1, 33, 4, 3, True, False, None),
        (256, 4, 1, 65, 8, 4, True, False, 64),
        (256, 4, 1, 257, 4, 8, True, False, None),
        (256, 4, 2, 257, 8, 8, True, True, None),
        (256, 4, 4, 257, 4, 3, True, True, 1),
        (256, 4, 5, 257, 4, 4, True, True, None),
        (256, 8, 1, 513, 4, 4, True, False, 64),
        (128, 1, 1, 257, 4, 4, False, False, None),
        (128, 2, 1, 257, 4, 3, True, False, None),
        (128, 2, 3, 193, 8, 8, True, True, 1),
        (128, 3, 1, 257, 4, 4, True, False, None),
        (128, 4, 1, 1, 4, 4, False, False, 1),
        (128, 4, 1, 31, 8, 8, False, False, None),
        (128, 4, 1, 33, 4, 3, True, False, None),
        (128, 4, 1, 65, 8, 4, True, False, 64),
        (128, 4, 1, 257, 4, 8, True, False, None),
        (128, 4, 2, 257, 8, 8, True, True, None),
        (128, 4, 4, 257, 4, 3, True, True, 1),
        (128, 8, 5, 513, 4, 4, True, True, None),
    ],
)
def test_kv_decode_zero_spill_full_matrix_parity_gpu(
    d: int,
    gqa: int,
    s_len: int,
    l_len: int,
    k_bits: int,
    v_bits: int,
    with_window: bool,
    causal: bool,
    sp_override: int | None,
) -> None:
    """Exact FP16 parity (out <= 1.5e-3, LSE <= 3e-3 vs FP32 dequantized SDPA, 0 NaN) across all zero-spill kernels."""
    rng = np.random.default_rng(70000 + d + gqa * 100 + s_len * 10 + l_len + k_bits * 3 + v_bits)
    b, h_kv = 1, 2
    h_q = h_kv * gqa
    scale = 1.0 / math.sqrt(d)
    q = mx.array((rng.standard_normal((b, h_q, s_len, d)) * 0.5).astype(np.float32), dtype=mx.float16)
    k = mx.array((rng.standard_normal((b, h_kv, l_len, d)) * 0.5).astype(np.float32), dtype=mx.float16)
    v = mx.array((rng.standard_normal((b, h_kv, l_len, d)) * 0.5).astype(np.float32), dtype=mx.float16)
    qk = mx.quantize(k, group_size=64, bits=k_bits)
    qv = mx.quantize(v, group_size=64, bits=v_bits)

    ksink = vsink = khot = vhot = None
    if with_window:
        ksink = mx.array((rng.standard_normal((b, h_kv, 8, d)) * 0.5).astype(np.float32), dtype=mx.float16)
        vsink = mx.array((rng.standard_normal((b, h_kv, 8, d)) * 0.5).astype(np.float32), dtype=mx.float16)
        khot = mx.array((rng.standard_normal((b, h_kv, 32, d)) * 0.5).astype(np.float32), dtype=mx.float16)
        vhot = mx.array((rng.standard_normal((b, h_kv, 32, d)) * 0.5).astype(np.float32), dtype=mx.float16)

    out, lse = kvd.flash_decode_quant_gqa_metal(
        q,
        qk,
        qv,
        scale=scale,
        mask="causal" if causal else None,
        k_bits=k_bits,
        v_bits=v_bits,
        k_sink_bf16=ksink,
        v_sink_bf16=vsink,
        k_hot_bf16=khot,
        v_hot_bf16=vhot,
        return_lse=True,
        num_splits=sp_override,
    )
    k_dq = mx.dequantize(*qk, group_size=64, bits=k_bits, dtype=mx.float32)  # guard: allow-fp32
    v_dq = mx.dequantize(*qv, group_size=64, bits=v_bits, dtype=mx.float32)  # guard: allow-fp32
    if with_window:
        assert ksink is not None and vsink is not None and khot is not None and vhot is not None
        k_ref = mx.concatenate([ksink.astype(mx.float32), k_dq, khot.astype(mx.float32)], axis=2)  # guard: allow-fp32
        v_ref = mx.concatenate([vsink.astype(mx.float32), v_dq, vhot.astype(mx.float32)], axis=2)  # guard: allow-fp32
    else:
        k_ref, v_ref = k_dq, v_dq
    mx.eval(out, lse, k_ref, v_ref)

    ref, ref_lse = _fp32_sdpa_ref(
        np.asarray(q.astype(mx.float32)),  # guard: allow-fp32
        np.asarray(k_ref),
        np.asarray(v_ref),
        scale=scale,
        causal=causal,
    )
    got = np.asarray(out.astype(mx.float32))  # guard: allow-fp32
    got_lse = np.asarray(lse)
    assert np.all(np.isfinite(got)) and np.all(np.isfinite(got_lse))
    max_abs = float(np.max(np.abs(got - ref)))
    lse_abs = float(np.max(np.abs(got_lse - ref_lse)))
    assert max_abs <= 1.5e-3, f"out drift {max_abs:.4e}"
    assert lse_abs <= 3e-3, f"lse drift {lse_abs:.4e}"


@pytest.mark.skipif(
    not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu),
    reason="Metal GPU required for ragged/empty/quarot FlashDecoding parity",
)
@pytest.mark.parametrize("d,h_q,h_kv", [(128, 32, 4), (256, 16, 4)])
def test_kv_decode_zero_spill_ragged_empty_quarot_gpu(d: int, h_q: int, h_kv: int) -> None:
    """Verify ragged empty rows (`0`), `row_starts > 0`, `KV_B=1` shared prefix, `direct_out` vs `sp=4`, & `q4_quarot`."""
    rng = np.random.default_rng(88000 + d)
    b, l_len = 4, 197
    scale = 1.0 / math.sqrt(d)
    q = mx.array((rng.standard_normal((b, h_q, 1, d)) * 0.5).astype(np.float32), dtype=mx.float16)
    k = mx.array((rng.standard_normal((b, h_kv, l_len, d)) * 0.5).astype(np.float32), dtype=mx.float16)
    v = mx.array((rng.standard_normal((b, h_kv, l_len, d)) * 0.5).astype(np.float32), dtype=mx.float16)
    qk = mx.quantize(k, group_size=64, bits=4)
    qv = mx.quantize(v, group_size=64, bits=4)

    r_starts = [0, 0, 17, 65]
    r_ends = [0, 1, 63, 197]
    o_sp1, l_sp1 = kvd.flash_decode_quant_gqa_metal(
        q, qk, qv, scale=scale, k_bits=4, v_bits=4, row_starts=r_starts, row_ends=r_ends, return_lse=True, num_splits=1
    )
    o_sp4, l_sp4 = kvd.flash_decode_quant_gqa_metal(
        q, qk, qv, scale=scale, k_bits=4, v_bits=4, row_starts=r_starts, row_ends=r_ends, return_lse=True, num_splits=4
    )
    k_dq = mx.dequantize(*qk, group_size=64, bits=4, dtype=mx.float32)  # guard: allow-fp32
    v_dq = mx.dequantize(*qv, group_size=64, bits=4, dtype=mx.float32)  # guard: allow-fp32
    mx.eval(o_sp1, l_sp1, o_sp4, l_sp4, k_dq, v_dq)
    ref, ref_lse = _fp32_sdpa_ref(
        np.asarray(q.astype(mx.float32)),  # guard: allow-fp32
        np.asarray(k_dq),
        np.asarray(v_dq),
        scale=scale,
        row_starts=r_starts,
        row_ends=r_ends,
    )
    for got_o, got_l in ((o_sp1, l_sp1), (o_sp4, l_sp4)):
        go = np.asarray(got_o.astype(mx.float32))  # guard: allow-fp32
        gl = np.asarray(got_l)
        assert np.all(np.isfinite(go)) and np.all(np.isfinite(gl))
        assert float(np.max(np.abs(go[0]))) == 0.0  # empty row 0 -> exact zero
        assert float(np.max(np.abs(gl[0] - (-1e38)))) == 0.0  # empty row 0 -> exact -1e38 lse
        assert float(np.max(np.abs(go - ref))) <= 1.5e-3
        assert float(np.max(np.abs(gl[1:] - ref_lse[1:]))) <= 3e-3
    assert float(mx.max(mx.abs(o_sp1.astype(mx.float32) - o_sp4.astype(mx.float32))).item()) <= 2e-4  # guard: allow-fp32

    # Explicit kv_b=1 shared-prefix broadcast across b=4 queries (both sp=1 direct_out & sp=4 Split-K + return_lse=True)
    qk_sh = tuple(x[:1] for x in qk)
    qv_sh = tuple(x[:1] for x in qv)
    o_sh1, l_sh1 = kvd.flash_decode_quant_gqa_metal(
        q, qk_sh, qv_sh, scale=scale, k_bits=4, v_bits=4, return_lse=True, num_splits=1
    )
    o_sh4, l_sh4 = kvd.flash_decode_quant_gqa_metal(
        q, qk_sh, qv_sh, scale=scale, k_bits=4, v_bits=4, return_lse=True, num_splits=4
    )
    mx.eval(o_sh1, l_sh1, o_sh4, l_sh4)
    ref_sh, ref_sh_lse = _fp32_sdpa_ref(
        np.asarray(q.astype(mx.float32)),  # guard: allow-fp32
        np.asarray(k_dq[:1]),
        np.asarray(v_dq[:1]),
        scale=scale,
    )
    for got_o, got_l in ((o_sh1, l_sh1), (o_sh4, l_sh4)):
        go = np.asarray(got_o.astype(mx.float32))  # guard: allow-fp32
        gl = np.asarray(got_l)
        assert np.all(np.isfinite(go)) and np.all(np.isfinite(gl))
        assert float(np.max(np.abs(go - ref_sh))) <= 1.5e-3
        assert float(np.max(np.abs(gl - ref_sh_lse))) <= 3e-3
    assert float(mx.max(mx.abs(o_sh1.astype(mx.float32) - o_sh4.astype(mx.float32))).item()) <= 2e-4  # guard: allow-fp32

    # q4_quarot end-to-end cache attend with Sink8+Hot32
    cache = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=True, bf16_window=True)
    k_bf = mx.array((rng.standard_normal((1, h_kv, 260, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    v_bf = mx.array((rng.standard_normal((1, h_kv, 260, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    q_bf = mx.array((rng.standard_normal((1, h_q, 1, d)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    cache.write(k_bf[:, :, :259, :], v_bf[:, :, :259, :])
    out_q = cache.attend(q_bf, k_bf[:, :, 259:, :], v_bf[:, :, 259:, :], scale=scale, mask="causal")
    k_f, v_f = cache.fetch_dequantized(out_dtype=mx.float32)  # guard: allow-fp32
    mx.eval(out_q, k_f, v_f)
    ref_q, _ = _fp32_sdpa_ref(
        np.asarray(q_bf.astype(mx.float32)),  # guard: allow-fp32
        np.asarray(k_f),
        np.asarray(v_f),
        scale=scale,
    )
    got_q = np.asarray(out_q.astype(mx.float32))  # guard: allow-fp32
    assert np.all(np.isfinite(got_q))
    assert float(np.max(np.abs(got_q - ref_q))) <= 1.2e-2
