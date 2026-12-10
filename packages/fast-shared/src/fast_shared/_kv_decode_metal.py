"""Zero-dequant Split-K GQA-sharing Metal FlashDecoding for packed quantized KV caches (`fs-1dob`, `fs-k7w2`).

Implements single-pass `Q @ K_q^T -> online softmax -> probs @ V_q` directly over packed
`group_size=64` affine quantized KV caches (`k_bits in {4, 8}`, `v_bits in {3, 4, 8}`) with:
  - Zero `[B, H_q, s_len, L]` scores/probs DRAM roundtrip
  - True GQA head sharing in registers (`gqa_tile <= 4` -> zero register spills on `D=128/256`)
  - Centered Magic Bit-OR IEEE-FP16 unpacking (`0x6400 | nib`, `0x5400 | byte`) & branchless `Q3`
  - Dual-issue `half4` inner K-dot & two-level local-block `half4 -> float4` V-accumulation
  - FOSCAR affine folding (arXiv:2611.09722) on both K and V (per-group scales/biases applied once)
  - SIMD-lane-distributed Block-16/32 lazy `exp2` rescaling (arXiv:2611.29092)
  - 2-token-per-SIMD `D=128` specialization for full 128B cache-line coalescing (`B >= 4` enabled w/ direct `sp==1` epilogue)
  - Direct `NUM_SPLITS == 1` epilogue eliminating Stage-2 launch & FP32 scratch DRAM roundtrip
  - Zero-copy strided `QuantizedKVCache` slices (`ensure_row_contiguous=False`)
  - Zero-copy `[1, H_kv, L_shared, ...]` shared-prefix KV broadcast across `B` queries & optional FP32 base-2 `lse` output
  - 1D per-slot ragged masks (`seq_lens` / `row_starts` / `row_ends` / `row_hot_lens`) with right-padding awareness
  - Optional inline BF16 Sink+Hot window (`Sink4+Hot32` / `Sink8+Hot32`) merged inside `split_id == 0`
  - Native `metal::bfloat` loads on Apple10 and zero small-buffer `device*` pointer casts
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache, partial
import os
import re
from typing import Any

import mlx.core as mx

LOG2E: float = 1.4426950408889634
LN2: float = 0.6931471805599453
DEFAULT_D128_BATCH_MIN_B: int = 4
DEFAULT_D128_BATCH_MIN_L: int = 2048


def kv_decode_metal_disabled() -> bool:
    """Return True if `FAST_SILICON_DISABLE_KV_DECODE_METAL` is set to a truthy value."""
    val = os.environ.get("FAST_SILICON_DISABLE_KV_DECODE_METAL", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _choose_gqa_tile(gqa: int) -> int:
    """Select register-safe GQA tile dividing `gqa` (`<= 4` avoids spills on `D=128/256`)."""
    for gt in (4, 3, 2, 1):
        if gqa % gt == 0:
            return gt
    return 1


def _center_and_scale_mult(bits: int) -> tuple[float, float]:
    """Return `(center_offset_in_int_units, scale_multiplier)` for exact centered FP16 Magic Bit-OR unpack.

    - `bits=4` (`0..15`):  `as_type<half>(0x6400 | n) - 1032.0h` = `n - 8.0`         (`scale_mult = 1.0`)
    - `bits=3` (`0..7`):   `as_type<half>(0x6400 | n) - 1028.0h` = `n - 4.0`         (`scale_mult = 1.0`)
    - `bits=8` (`0..255`): `as_type<half>(0x5400 | n) - 72.0h`   = `(n - 128.0)/16`  (`scale_mult = 16.0`)
    """
    if bits == 4:
        return 8.0, 1.0
    if bits == 3:
        return 4.0, 1.0
    if bits == 8:
        return 128.0, 16.0
    raise ValueError(f"Unsupported bits={bits}")


def _unpack_setup_code(d: int, bits: int, prefix: str) -> str:
    """Loop-invariant per-lane addressing constants (zero `simd_shuffle`, zero inner branches)."""
    if d == 256:
        if bits == 4:
            return f"const uint {prefix}_w_lane = lane;"
        if bits == 8:
            return f"const uint {prefix}_w_lane = lane * 2u;"
        if bits == 3:
            return (
                f"const uint {prefix}_sub = lane & 3u;\n"
                f"    const uint {prefix}_q3 = (lane >> 2) * 3u;\n"
                f"    const uint {prefix}_w0_lane = {prefix}_q3 + (({prefix}_sub <= 1u) ? 0u : (({prefix}_sub == 2u) ? 1u : 2u));\n"
                f"    const uint {prefix}_w1_lane = {prefix}_q3 + (({prefix}_sub == 0u) ? 0u : (({prefix}_sub == 1u) ? 1u : 2u));\n"
                f"    const uint {prefix}_sh_lo = ({prefix}_sub == 0u) ? 0u : (({prefix}_sub == 1u) ? 24u : (({prefix}_sub == 2u) ? 16u : 8u));\n"
                f"    const uint {prefix}_sh_hi = ({prefix}_sub == 1u) ? 8u : (({prefix}_sub == 2u) ? 16u : 0u);\n"
                f"    const uint {prefix}_m_hi  = ({prefix}_sub == 1u) ? 0xFFFFFF00u : (({prefix}_sub == 2u) ? 0xFFFF0000u : 0u);"
            )
    raise ValueError(f"Unsupported (D={d}, bits={bits})")


def _unpack_load_half4(
    d: int,
    bits: int,
    *,
    arr_w: str,
    h_base: str,
    t_expr: str,
    t_stride: str,
    prefix: str,
    out_var: str,
    indent: str = "                ",
) -> str:
    """Emit centered Magic Bit-OR unpack into `half4 {out_var}0` and `half4 {out_var}1` (8 elems/lane)."""
    if d != 256:
        raise ValueError(f"Unsupported D={d}")
    lines: list[str] = []
    if bits == 4:
        lines.append(f"{indent}const uint {prefix}_w = {arr_w}[{h_base} + size_t({t_expr}) * {t_stride} + {prefix}_w_lane];")
        lines.append(f"{indent}const ushort {prefix}_lo = ushort({prefix}_w);")
        lines.append(f"{indent}const ushort {prefix}_hi = ushort({prefix}_w >> 16);")
        lines.append(f"{indent}const ushort4 {prefix}_u0 = (ushort4({prefix}_lo, {prefix}_lo >> 4, {prefix}_lo >> 8, {prefix}_lo >> 12) & ushort4(0x000Fu)) | ushort4(0x6400u);")
        lines.append(f"{indent}const ushort4 {prefix}_u1 = (ushort4({prefix}_hi, {prefix}_hi >> 4, {prefix}_hi >> 8, {prefix}_hi >> 12) & ushort4(0x000Fu)) | ushort4(0x6400u);")
        lines.append(f"{indent}const half4 {out_var}0 = as_type<half4>({prefix}_u0) - half4(1032.0h);")
        lines.append(f"{indent}const half4 {out_var}1 = as_type<half4>({prefix}_u1) - half4(1032.0h);")
    elif bits == 8:
        lines.append(f"{indent}const size_t {prefix}_off = {h_base} + size_t({t_expr}) * {t_stride} + {prefix}_w_lane;")
        lines.append(f"{indent}const uint {prefix}_w0 = {arr_w}[{prefix}_off];")
        lines.append(f"{indent}const uint {prefix}_w1 = {arr_w}[{prefix}_off + 1u];")
        lines.append(f"{indent}const ushort4 {prefix}_u0 = ushort4(ushort({prefix}_w0 & 0xFFu), ushort(({prefix}_w0 >> 8) & 0xFFu), ushort(({prefix}_w0 >> 16) & 0xFFu), ushort({prefix}_w0 >> 24)) | ushort4(0x5400u);")
        lines.append(f"{indent}const ushort4 {prefix}_u1 = ushort4(ushort({prefix}_w1 & 0xFFu), ushort(({prefix}_w1 >> 8) & 0xFFu), ushort(({prefix}_w1 >> 16) & 0xFFu), ushort({prefix}_w1 >> 24)) | ushort4(0x5400u);")
        lines.append(f"{indent}const half4 {out_var}0 = as_type<half4>({prefix}_u0) - half4(72.0h);")
        lines.append(f"{indent}const half4 {out_var}1 = as_type<half4>({prefix}_u1) - half4(72.0h);")
    elif bits == 3:
        lines.append(f"{indent}const size_t {prefix}_tb = {h_base} + size_t({t_expr}) * {t_stride};")
        lines.append(f"{indent}const uint {prefix}_b24 = ({arr_w}[{prefix}_tb + {prefix}_w0_lane] >> {prefix}_sh_lo) | (({arr_w}[{prefix}_tb + {prefix}_w1_lane] << {prefix}_sh_hi) & {prefix}_m_hi);")
        lines.append(f"{indent}const ushort {prefix}_lo = ushort({prefix}_b24);")
        lines.append(f"{indent}const ushort {prefix}_hi = ushort({prefix}_b24 >> 12);")
        lines.append(f"{indent}const ushort4 {prefix}_u0 = (ushort4({prefix}_lo, {prefix}_lo >> 3, {prefix}_lo >> 6, {prefix}_lo >> 9) & ushort4(0x0007u)) | ushort4(0x6400u);")
        lines.append(f"{indent}const ushort4 {prefix}_u1 = (ushort4({prefix}_hi, {prefix}_hi >> 3, {prefix}_hi >> 6, {prefix}_hi >> 9) & ushort4(0x0007u)) | ushort4(0x6400u);")
        lines.append(f"{indent}const half4 {out_var}0 = as_type<half4>({prefix}_u0) - half4(1028.0h);")
        lines.append(f"{indent}const half4 {out_var}1 = as_type<half4>({prefix}_u1) - half4(1028.0h);")
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return "\n".join(lines)


def _unpack_load_half4_off(
    d: int,
    bits: int,
    *,
    arr_w: str,
    off_var: str,
    prefix: str,
    out_var: str,
    indent: str = "                ",
) -> str:
    """Strength-reduced Magic Bit-OR unpack reading from pre-incremented `size_t` offset (`fs-ecqs`)."""
    if d != 256:
        raise ValueError(f"Unsupported D={d}")
    lines: list[str] = []
    if bits == 4:
        lines.append(f"{indent}const uint {prefix}_w = {arr_w}[{off_var}];")
        lines.append(f"{indent}const ushort {prefix}_lo = ushort({prefix}_w);")
        lines.append(f"{indent}const ushort {prefix}_hi = ushort({prefix}_w >> 16);")
        lines.append(f"{indent}const ushort4 {prefix}_u0 = (ushort4({prefix}_lo, {prefix}_lo >> 4, {prefix}_lo >> 8, {prefix}_lo >> 12) & ushort4(0x000Fu)) | ushort4(0x6400u);")
        lines.append(f"{indent}const ushort4 {prefix}_u1 = (ushort4({prefix}_hi, {prefix}_hi >> 4, {prefix}_hi >> 8, {prefix}_hi >> 12) & ushort4(0x000Fu)) | ushort4(0x6400u);")
        lines.append(f"{indent}const half4 {out_var}0 = as_type<half4>({prefix}_u0) - half4(1032.0h);")
        lines.append(f"{indent}const half4 {out_var}1 = as_type<half4>({prefix}_u1) - half4(1032.0h);")
    elif bits == 8:
        lines.append(f"{indent}const uint {prefix}_w0 = {arr_w}[{off_var}];")
        lines.append(f"{indent}const uint {prefix}_w1 = {arr_w}[{off_var} + 1u];")
        lines.append(f"{indent}const ushort4 {prefix}_u0 = ushort4(ushort({prefix}_w0 & 0xFFu), ushort(({prefix}_w0 >> 8) & 0xFFu), ushort(({prefix}_w0 >> 16) & 0xFFu), ushort({prefix}_w0 >> 24)) | ushort4(0x5400u);")
        lines.append(f"{indent}const ushort4 {prefix}_u1 = ushort4(ushort({prefix}_w1 & 0xFFu), ushort(({prefix}_w1 >> 8) & 0xFFu), ushort(({prefix}_w1 >> 16) & 0xFFu), ushort({prefix}_w1 >> 24)) | ushort4(0x5400u);")
        lines.append(f"{indent}const half4 {out_var}0 = as_type<half4>({prefix}_u0) - half4(72.0h);")
        lines.append(f"{indent}const half4 {out_var}1 = as_type<half4>({prefix}_u1) - half4(72.0h);")
    elif bits == 3:
        lines.append(f"{indent}const uint {prefix}_b24 = ({arr_w}[{off_var} + {prefix}_w0_lane] >> {prefix}_sh_lo) | (({arr_w}[{off_var} + {prefix}_w1_lane] << {prefix}_sh_hi) & {prefix}_m_hi);")
        lines.append(f"{indent}const ushort {prefix}_lo = ushort({prefix}_b24);")
        lines.append(f"{indent}const ushort {prefix}_hi = ushort({prefix}_b24 >> 12);")
        lines.append(f"{indent}const ushort4 {prefix}_u0 = (ushort4({prefix}_lo, {prefix}_lo >> 3, {prefix}_lo >> 6, {prefix}_lo >> 9) & ushort4(0x0007u)) | ushort4(0x6400u);")
        lines.append(f"{indent}const ushort4 {prefix}_u1 = (ushort4({prefix}_hi, {prefix}_hi >> 3, {prefix}_hi >> 6, {prefix}_hi >> 9) & ushort4(0x0007u)) | ushort4(0x6400u);")
        lines.append(f"{indent}const half4 {out_var}0 = as_type<half4>({prefix}_u0) - half4(1028.0h);")
        lines.append(f"{indent}const half4 {out_var}1 = as_type<half4>({prefix}_u1) - half4(1028.0h);")
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return "\n".join(lines)


def _choose_num_splits(
    b: int,
    h_kv: int,
    s_len: int,
    l_len: int,
    *,
    n_gqa_tiles: int = 1,
    head_dim: int = 256,
) -> int:
    """Adaptive Split-K selector maximizing Apple Silicon GPU occupancy.

    When `base_tgs >= target` (e.g. `B >= 8..32` at `L <= 4096` or `B >= 16` at `L <= 8192`),
    returns `1` so the fused direct epilogue avoids a Stage-2 reduce launch and FP32 DRAM roundtrip;
    at `B == 4` (`base_tgs == 32`), keeps `sp == 2` (`64` TGs) which measured `1.08x` vs `1.00x` on M5.
    """
    del head_dim
    if l_len <= 128:
        return 1
    base_tgs = b * h_kv * n_gqa_tiles * max(1, (s_len + 3) // 4)
    if l_len <= 1024:
        target = 32
    elif l_len <= 4096:
        target = 64
    else:
        target = 128
    splits = max(1, target // max(1, base_tgs))
    for p in (1, 2, 4, 8, 16, 32):
        if splits <= p:
            splits = p
            break
    else:
        splits = 32
    while splits > 1 and (l_len // splits) < 64:
        splits //= 2
    return splits


def _emit_butterfly_max(var: str, block_t: int, indent: str) -> str:
    lines: list[str] = []
    step = 1
    while step < block_t:
        lines.append(f"{indent}{var} = metal::max({var}, simd_shuffle_xor({var}, {step}));")
        step <<= 1
    return "\n".join(lines)


def _emit_butterfly_sum(var: str, block_t: int, indent: str) -> str:
    lines: list[str] = []
    step = 1
    while step < block_t:
        lines.append(f"{indent}{var} += simd_shuffle_xor({var}, {step});")
        step <<= 1
    return "\n".join(lines)


def _emit_valid_range_code(has_sink_hot: bool, has_ragged: bool) -> str:
    """Emit unified per-slot `[sink_start, sink_end)`, `[valid_q_start, valid_q_end)`, `[hot_start, hot_end)`."""
    if not has_ragged:
        if has_sink_hot:
            return """
    const uint n_sinks_p = params[9];
    const uint n_hot_p   = params[10];
    const uint l_tot_p   = n_sinks_p + L_LEN + n_hot_p;
    const uint valid_end = (is_causal != 0u)
        ? ((l_tot_p > S_LEN) ? (l_tot_p - S_LEN + sq_clamped + 1u) : min(l_tot_p, sq_clamped + 1u))
        : l_tot_p;
    const uint sink_start    = 0u;
    const uint sink_end      = min(n_sinks_p, valid_end);
    const uint valid_q_start = 0u;
    const uint valid_q_end   = (valid_end > n_sinks_p) ? min(L_LEN, valid_end - n_sinks_p) : 0u;
    const uint hot_start     = 0u;
    const uint hot_end       = (valid_end > n_sinks_p + L_LEN) ? min(n_hot_p, valid_end - n_sinks_p - L_LEN) : 0u;
            """
        return """
    const uint valid_q_start = 0u;
    const uint valid_q_end   = (is_causal != 0u)
        ? ((L_LEN > S_LEN) ? (L_LEN - S_LEN + sq_clamped + 1u) : min(L_LEN, sq_clamped + 1u))
        : L_LEN;
        """

    if has_sink_hot:
        return """
    const uint n_sinks_p   = params[9];
    const uint n_hot_p     = params[10];
    const uint use_row_hot = params[14];
    const uint l_tot_max   = n_sinks_p + L_LEN + n_hot_p;
    const uint r_end_base  = min(REnds[b_idx], l_tot_max);
    const uint r_start     = min(RStarts[b_idx], r_end_base);
    const uint valid_end_raw = (is_causal != 0u)
        ? ((r_end_base > S_LEN) ? (r_end_base - S_LEN + sq_clamped + 1u) : min(r_end_base, sq_clamped + 1u))
        : r_end_base;
    const uint valid_end = max(r_start, valid_end_raw);
    uint sink_start    = 0u;
    uint sink_end      = 0u;
    uint valid_q_start = 0u;
    uint valid_q_end   = 0u;
    uint hot_start     = 0u;
    uint hot_end       = 0u;
    if (use_row_hot != 0u) {
        const uint s_b            = min(n_sinks_p, r_end_base);
        const uint rem_after_sink = r_end_base - s_b;
        const uint h_b            = min(min(n_hot_p, RHotLens[b_idx]), rem_after_sink);
        const uint q_len_b        = min(L_LEN, rem_after_sink - h_b);
        const uint hot_off        = s_b + q_len_b;
        sink_start    = min(s_b, r_start);
        sink_end      = min(s_b, valid_end);
        valid_q_start = (r_start > s_b) ? min(q_len_b, r_start - s_b) : 0u;
        valid_q_end   = (valid_end > s_b) ? min(q_len_b, valid_end - s_b) : 0u;
        hot_start     = (r_start > hot_off) ? min(h_b, r_start - hot_off) : 0u;
        hot_end       = (valid_end > hot_off) ? min(h_b, valid_end - hot_off) : 0u;
    } else {
        const uint hot_off = n_sinks_p + L_LEN;
        sink_start    = min(n_sinks_p, r_start);
        sink_end      = min(n_sinks_p, valid_end);
        valid_q_start = (r_start > n_sinks_p) ? min(L_LEN, r_start - n_sinks_p) : 0u;
        valid_q_end   = (valid_end > n_sinks_p) ? min(L_LEN, valid_end - n_sinks_p) : 0u;
        hot_start     = (r_start > hot_off) ? min(n_hot_p, r_start - hot_off) : 0u;
        hot_end       = (valid_end > hot_off) ? min(n_hot_p, valid_end - hot_off) : 0u;
    }
        """

    return """
    const uint r_end_base = min(REnds[b_idx], L_LEN);
    const uint r_start    = min(RStarts[b_idx], r_end_base);
    const uint valid_end_raw = (is_causal != 0u)
        ? ((r_end_base > S_LEN) ? (r_end_base - S_LEN + sq_clamped + 1u) : min(r_end_base, sq_clamped + 1u))
        : r_end_base;
    const uint valid_q_start = r_start;
    const uint valid_q_end   = max(r_start, valid_end_raw);
    """


def _emit_reduce_and_store(
    *,
    head_dim: int,
    gqa_tile: int,
    sg_q: int,
    sg_t: int,
    direct_out: bool,
    return_lse: bool,
    lane_zero_expr: str,
    writer_guard_extra: str,
) -> str:
    """Emit threadgroup reduction & store (Split-K partial FP32 or fused `NUM_SPLITS==1` direct epilogue)."""
    num_sg = sg_q * sg_t
    elems = 8
    d_u = f"{head_dim}u"
    guard_cond = f"active_sq{writer_guard_extra}"

    if sg_t == 1:
        st_l = [f"    if ({guard_cond}) {{"]
        for g in range(gqa_tile):
            if direct_out:
                st_l.append(f"        const size_t slot_{g} = (size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq;")
                st_l.append(f"        const float inv_l_{g} = (l_{g} > 0.0f) ? (1.0f / l_{g}) : 0.0f;")
                if return_lse:
                    st_l.append(
                        f"        if ({lane_zero_expr}) {{ lse[slot_{g}] = (l_{g} > 0.0f) ? (m_{g} + metal::log2(l_{g})) : -1e38f; }}"
                    )
                st_l.append(f"        const size_t ob_{g} = slot_{g} * {d_u} + d0;")
                st_l.append(
                    f"        out[ob_{g}+0u] = T(o0_{g}.x * inv_l_{g}); out[ob_{g}+1u] = T(o0_{g}.y * inv_l_{g}); "
                    f"out[ob_{g}+2u] = T(o0_{g}.z * inv_l_{g}); out[ob_{g}+3u] = T(o0_{g}.w * inv_l_{g});"
                )
                st_l.append(
                    f"        out[ob_{g}+4u] = T(o1_{g}.x * inv_l_{g}); out[ob_{g}+5u] = T(o1_{g}.y * inv_l_{g}); "
                    f"out[ob_{g}+6u] = T(o1_{g}.z * inv_l_{g}); out[ob_{g}+7u] = T(o1_{g}.w * inv_l_{g});"
                )
            else:
                st_l.append(
                    f"        const size_t slot_{g} = ((size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq) * NUM_SPLITS + split_id;"
                )
                st_l.append(f"        if ({lane_zero_expr}) {{ m_out[slot_{g}] = m_{g}; l_out[slot_{g}] = l_{g}; }}")
                st_l.append(f"        const size_t ob_{g} = slot_{g} * {d_u} + d0;")
                st_l.append(
                    f"        o_out[ob_{g}+0u] = o0_{g}.x; o_out[ob_{g}+1u] = o0_{g}.y; "
                    f"o_out[ob_{g}+2u] = o0_{g}.z; o_out[ob_{g}+3u] = o0_{g}.w;"
                )
                st_l.append(
                    f"        o_out[ob_{g}+4u] = o1_{g}.x; o_out[ob_{g}+5u] = o1_{g}.y; "
                    f"o_out[ob_{g}+6u] = o1_{g}.z; o_out[ob_{g}+7u] = o1_{g}.w;"
                )
        st_l.append("    }")
        return "\n".join(st_l)

    r_l = [
        f"    threadgroup float sh_m[{num_sg}];",
        f"    threadgroup float sh_l[{num_sg}];",
        f"    threadgroup float sh_o[{num_sg * head_dim}];",
    ]
    for g in range(gqa_tile):
        r_l.append(f"    {{ // TG reduce g={g}")
        r_l.append(f"        const uint sg_slot = sg_q * {sg_t}u + sg_t;")
        if writer_guard_extra:
            r_l.append(f"        if ({writer_guard_extra.removeprefix(' && ')}) {{")
            r_l.append(f"            if ({lane_zero_expr}) {{ sh_m[sg_slot] = m_{g}; sh_l[sg_slot] = l_{g}; }}")
            r_l.append(f"            threadgroup float* dst_s = sh_o + sg_slot * {d_u} + d0;")
            r_l.append(f"            dst_s[0] = o0_{g}.x; dst_s[1] = o0_{g}.y; dst_s[2] = o0_{g}.z; dst_s[3] = o0_{g}.w;")
            r_l.append(f"            dst_s[4] = o1_{g}.x; dst_s[5] = o1_{g}.y; dst_s[6] = o1_{g}.z; dst_s[7] = o1_{g}.w;")
            r_l.append("        }")
        else:
            r_l.append(f"        if ({lane_zero_expr}) {{ sh_m[sg_slot] = m_{g}; sh_l[sg_slot] = l_{g}; }}")
            r_l.append(f"        threadgroup float* dst_s = sh_o + sg_slot * {d_u} + d0;")
            r_l.append(f"        dst_s[0] = o0_{g}.x; dst_s[1] = o0_{g}.y; dst_s[2] = o0_{g}.z; dst_s[3] = o0_{g}.w;")
            r_l.append(f"        dst_s[4] = o1_{g}.x; dst_s[5] = o1_{g}.y; dst_s[6] = o1_{g}.z; dst_s[7] = o1_{g}.w;")
        r_l.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
        r_l.append(f"        if (sg_t == 0u && {guard_cond}) {{")
        r_l.append(f"            const uint q_off = sg_q * {sg_t}u;")
        r_l.append("            float m_all = -1e38f;")
        r_l.append("            #pragma unroll")
        r_l.append(f"            for (uint s = 0u; s < {sg_t}u; ++s) {{")
        r_l.append("                if (sh_l[q_off + s] > 0.0f) m_all = metal::max(m_all, sh_m[q_off + s]);")
        r_l.append("            }")
        r_l.append("            float l_all = 0.0f;")
        r_l.append(f"            float w_sg[{sg_t}];")
        r_l.append("            #pragma unroll")
        r_l.append(f"            for (uint s = 0u; s < {sg_t}u; ++s) {{")
        r_l.append("                float ls = sh_l[q_off + s];")
        r_l.append("                float w = (ls > 0.0f) ? metal::exp2(sh_m[q_off + s] - m_all) : 0.0f;")
        r_l.append("                w_sg[s] = w; l_all += ls * w;")
        r_l.append("            }")
        if direct_out:
            r_l.append(f"            const size_t out_slot = (size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq;")
            r_l.append("            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;")
            if return_lse:
                r_l.append(
                    f"            if ({lane_zero_expr}) {{ lse[out_slot] = (l_all > 0.0f) ? (m_all + metal::log2(l_all)) : -1e38f; }}"
                )
            r_l.append(f"            const size_t ob = out_slot * {d_u} + d0;")
            for i in range(elems):
                r_l.append(f"            float acc_{i} = 0.0f;")
                r_l.append("            #pragma unroll")
                r_l.append(
                    f"            for (uint s = 0u; s < {sg_t}u; ++s) acc_{i} = metal::fma(sh_o[(q_off + s) * {d_u} + d0 + {i}u], w_sg[s], acc_{i});"
                )
                r_l.append(f"            out[ob + {i}u] = T(acc_{i} * inv_l);")
        else:
            r_l.append(
                f"            const size_t out_slot = ((size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq) * NUM_SPLITS + split_id;"
            )
            r_l.append(f"            if ({lane_zero_expr}) {{ m_out[out_slot] = m_all; l_out[out_slot] = l_all; }}")
            r_l.append(f"            const size_t ob = out_slot * {d_u} + d0;")
            for i in range(elems):
                r_l.append(f"            float acc_{i} = 0.0f;")
                r_l.append("            #pragma unroll")
                r_l.append(
                    f"            for (uint s = 0u; s < {sg_t}u; ++s) acc_{i} = metal::fma(sh_o[(q_off + s) * {d_u} + d0 + {i}u], w_sg[s], acc_{i});"
                )
                r_l.append(f"            o_out[ob + {i}u] = acc_{i};")
        r_l.append("        }")
        if g + 1 < gqa_tile:
            r_l.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
        r_l.append("    }")
    return "\n".join(r_l)


@lru_cache(maxsize=256)
def _build_flash_decode_d256_kernel(
    k_bits: int,
    v_bits: int,
    gqa_tile: int,
    sg_q: int,
    sg_t: int,
    block_t: int,
    has_sink_hot: bool,
    has_ragged: bool = False,
    direct_out: bool = False,
    return_lse: bool = False,
) -> Any:
    """Single-pass Split-K GQA-sharing `D=256` FlashDecoding kernel (FOSCAR + Block-16 lazy `exp2`)."""
    head_dim = 256
    bt_mask = block_t - 1

    k_center, k_smult = _center_and_scale_mult(k_bits)
    v_center, v_smult = _center_and_scale_mult(v_bits)
    k_setup = _unpack_setup_code(head_dim, k_bits, "k")
    v_setup = _unpack_setup_code(head_dim, v_bits, "v")

    q_decl_l: list[str] = []
    for g in range(gqa_tile):
        q_decl_l.append(f"    half4 q0_{g} = half4(0.0h);")
        q_decl_l.append(f"    half4 q1_{g} = half4(0.0h);")
        q_decl_l.append(f"    float qsum_{g} = 0.0f;")
    q_decl_l.append("    if (active_sq) {")
    for g in range(gqa_tile):
        q_decl_l.append(
            f"        const size_t qb_{g} = ((size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq) * 256u + d0;"
        )
        q_decl_l.append(
            f"        float4 qf0_{g} = float4(float(Q[qb_{g} + 0u]), float(Q[qb_{g} + 1u]), float(Q[qb_{g} + 2u]), float(Q[qb_{g} + 3u]));"
        )
        q_decl_l.append(
            f"        float4 qf1_{g} = float4(float(Q[qb_{g} + 4u]), float(Q[qb_{g} + 5u]), float(Q[qb_{g} + 6u]), float(Q[qb_{g} + 7u]));"
        )
        q_decl_l.append(f"        q0_{g} = half4(qf0_{g}); q1_{g} = half4(qf1_{g});")
        q_decl_l.append(
            f"        qsum_{g} = ((qf0_{g}.x + qf0_{g}.y) + (qf0_{g}.z + qf0_{g}.w)) + ((qf1_{g}.x + qf1_{g}.y) + (qf1_{g}.z + qf1_{g}.w));"
        )
    q_decl_l.append("    }")
    q_load_block = "\n".join(q_decl_l)

    state_l: list[str] = []
    for g in range(gqa_tile):
        state_l.append(f"    float m_{g} = -1e38f; float l_{g} = 0.0f;")
        state_l.append(f"    float4 o0_{g} = float4(0.0f); float4 o1_{g} = float4(0.0f);")
    state_decls = "\n".join(state_l)

    def _emit_score_tok(tok_var: str, r_var: str, indent: str, *, use_inc: bool = False) -> str:
        if use_inc:
            k_load = _unpack_load_half4_off(
                head_dim,
                k_bits,
                arr_w="Kw",
                off_var="kw_off",
                prefix="k",
                out_var="kh",
                indent=indent,
            )
            ls = [
                f"{indent}const float ks_raw = float(Ks[ks_off]);",
                f"{indent}const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[kb_off]));",
                f"{indent}const float ks_eff = ks_raw * {k_smult:.1f}f;",
                k_load,
                f"{indent}ks_off += ks_t_stride; kb_off += kb_t_stride; kw_off += kw_t_stride;",
            ]
        else:
            k_load = _unpack_load_half4(
                head_dim,
                k_bits,
                arr_w="Kw",
                h_base="kw_h_base",
                t_expr=tok_var,
                t_stride="kw_t_stride",
                prefix="k",
                out_var="kh",
                indent=indent,
            )
            ls = [
                f"{indent}const float ks_raw = float(Ks[ks_h_base + size_t({tok_var}) * ks_t_stride + grp]);",
                f"{indent}const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[kb_h_base + size_t({tok_var}) * kb_t_stride + grp]));",
                f"{indent}const float ks_eff = ks_raw * {k_smult:.1f}f;",
                k_load,
            ]
        for g in range(gqa_tile):
            ls.append(f"{indent}half4 dp_{g} = metal::fma(q1_{g}, kh1, q0_{g} * kh0);")
            ls.append(f"{indent}float kd_{g} = (float(dp_{g}.x) + float(dp_{g}.y)) + (float(dp_{g}.z) + float(dp_{g}.w));")
            ls.append(f"{indent}float psum_{g} = metal::fma(kd_{g}, ks_eff, kb_c * qsum_{g});")
            ls.append(f"{indent}float sc_{g} = simd_sum(psum_{g}) * scale_log2e;")
            ls.append(f"{indent}if (lane_bt == {r_var}) s_lane_{g} = sc_{g};")
        return "\n".join(ls)

    def _emit_block_softmax_and_v(is_partial: bool, indent: str) -> str:
        ls: list[str] = []
        for g in range(gqa_tile):
            ls.append(f"{indent}float mb_{g} = s_lane_{g};")
            ls.append(_emit_butterfly_max(f"mb_{g}", block_t, indent))
            ls.append(f"{indent}float m_new_{g} = (l_{g} > 0.0f) ? metal::max(m_{g}, mb_{g}) : mb_{g};")
            ls.append(f"{indent}float beta_{g} = metal::exp2(mb_{g} - m_new_{g});")
            ls.append(f"{indent}if (l_{g} == 0.0f || mb_{g} > m_{g}) {{")
            ls.append(f"{indent}    float alpha = (l_{g} > 0.0f) ? metal::exp2(m_{g} - m_new_{g}) : 0.0f;")
            ls.append(f"{indent}    m_{g} = m_new_{g}; l_{g} *= alpha; o0_{g} *= alpha; o1_{g} *= alpha;")
            ls.append(f"{indent}}}")
            if is_partial:
                ls.append(f"{indent}float p_loc_{g} = (lane_bt < valid_n) ? metal::exp2(s_lane_{g} - mb_{g}) : 0.0f;")
            else:
                ls.append(f"{indent}float p_loc_{g} = metal::exp2(s_lane_{g} - mb_{g});")
            ls.append(f"{indent}float lb_{g} = p_loc_{g};")
            ls.append(_emit_butterfly_sum(f"lb_{g}", block_t, indent))
            ls.append(f"{indent}l_{g} = metal::fma(lb_{g}, beta_{g}, l_{g});")

        for g in range(gqa_tile):
            ls.append(f"{indent}half4 ob0_{g} = half4(0.0h); half4 ob1_{g} = half4(0.0h); float pb_blk_{g} = 0.0f;")

        if not is_partial:
            vw_init_extra = "" if v_bits == 3 else " + v_w_lane"
            ls.append(f"{indent}size_t vs_off = vs_h_base + size_t(tok0) * vs_t_stride + grp;")
            ls.append(f"{indent}size_t vb_off = vb_h_base + size_t(tok0) * vb_t_stride + grp;")
            ls.append(f"{indent}size_t vw_off = vw_h_base + size_t(tok0) * vw_t_stride{vw_init_extra};")

        if is_partial:
            ls.append(f"{indent}for (uint r = 0u; r < valid_n; ++r) {{")
            ls.append(f"{indent}    const uint tok = tok0 + r;")
            ls.append(f"{indent}    const float vs_raw = float(Vs[vs_h_base + size_t(tok) * vs_t_stride + grp]);")
            ls.append(f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[vb_h_base + size_t(tok) * vb_t_stride + grp]));")
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            ls.append(
                _unpack_load_half4(
                    head_dim,
                    v_bits,
                    arr_w="Vw",
                    h_base="vw_h_base",
                    t_expr="tok",
                    t_stride="vw_t_stride",
                    prefix="v",
                    out_var="vh",
                    indent=indent + "    ",
                )
            )
        else:
            if block_t <= 8:
                ls.append(f"{indent}#pragma unroll")
            ls.append(f"{indent}for (uint r = 0u; r < {block_t}u; ++r) {{")
            ls.append(f"{indent}    const float vs_raw = float(Vs[vs_off]);")
            ls.append(f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[vb_off]));")
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            ls.append(
                _unpack_load_half4_off(
                    head_dim,
                    v_bits,
                    arr_w="Vw",
                    off_var="vw_off",
                    prefix="v",
                    out_var="vh",
                    indent=indent + "    ",
                )
            )
            ls.append(f"{indent}    vs_off += vs_t_stride; vb_off += vb_t_stride; vw_off += vw_t_stride;")
        for g in range(gqa_tile):
            # Constant-lane simd_broadcast(0) + simd_shuffle_rotate_down(1) avoids dynamic shuffle & unroll bloat (`fs-ecqs`).
            ls.append(f"{indent}    const float pv_{g} = simd_broadcast(p_loc_{g}, 0u);")
            ls.append(f"{indent}    p_loc_{g} = simd_shuffle_rotate_down(p_loc_{g}, 1u);")
            ls.append(f"{indent}    pb_blk_{g} = metal::fma(pv_{g}, vb_c, pb_blk_{g});")
            ls.append(f"{indent}    const half ps_{g} = half(pv_{g} * vs_eff);")
            ls.append(f"{indent}    ob0_{g} = metal::fma(half4(ps_{g}), vh0, ob0_{g});")
            ls.append(f"{indent}    ob1_{g} = metal::fma(half4(ps_{g}), vh1, ob1_{g});")
        ls.append(f"{indent}}}")

        for g in range(gqa_tile):
            ls.append(f"{indent}o0_{g} = metal::fma(float4(ob0_{g}) + pb_blk_{g}, beta_{g}, o0_{g});")
            ls.append(f"{indent}o1_{g} = metal::fma(float4(ob1_{g}) + pb_blk_{g}, beta_{g}, o1_{g});")
        return "\n".join(ls)

    s_lane_decls = "\n".join(f"                float s_lane_{g} = -1e38f;" for g in range(gqa_tile))

    sink_hot_code = ""
    if has_sink_hot:
        def _emit_bf16_loop(k_name: str, v_name: str, start_var: str, end_var: str, base_var: str) -> str:
            lines = [
                f"        for (uint tok = {start_var} + sg_t; tok < {end_var}; tok += {sg_t}u) {{",
                f"            const size_t tb = {base_var} + size_t(tok) * 256u + d0;",
                f"            const float4 kf0 = float4(float({k_name}[tb+0u]), float({k_name}[tb+1u]), float({k_name}[tb+2u]), float({k_name}[tb+3u]));",
                f"            const float4 kf1 = float4(float({k_name}[tb+4u]), float({k_name}[tb+5u]), float({k_name}[tb+6u]), float({k_name}[tb+7u]));",
            ]
            for g in range(gqa_tile):
                lines.append(f"            float4 dp_{g} = metal::fma(float4(q1_{g}), kf1, float4(q0_{g}) * kf0);")
                lines.append(f"            float sc_{g} = simd_sum((dp_{g}.x + dp_{g}.y) + (dp_{g}.z + dp_{g}.w)) * scale_log2e;")
            lines.append(f"            const float4 vf0 = float4(float({v_name}[tb+0u]), float({v_name}[tb+1u]), float({v_name}[tb+2u]), float({v_name}[tb+3u]));")
            lines.append(f"            const float4 vf1 = float4(float({v_name}[tb+4u]), float({v_name}[tb+5u]), float({v_name}[tb+6u]), float({v_name}[tb+7u]));")
            for g in range(gqa_tile):
                lines.append(f"            float m_new_{g} = (l_{g} > 0.0f) ? metal::max(m_{g}, sc_{g}) : sc_{g};")
                lines.append(f"            float alpha_{g} = (l_{g} > 0.0f) ? metal::exp2(m_{g} - m_new_{g}) : 0.0f;")
                lines.append(f"            float pv_{g} = metal::exp2(sc_{g} - m_new_{g});")
                lines.append(f"            l_{g} = metal::fma(l_{g}, alpha_{g}, pv_{g}); m_{g} = m_new_{g};")
                lines.append(f"            o0_{g} = metal::fma(o0_{g}, alpha_{g}, pv_{g} * vf0);")
                lines.append(f"            o1_{g} = metal::fma(o1_{g}, alpha_{g}, pv_{g} * vf1);")
            lines.append("        }")
            return "\n".join(lines)

        sink_hot_code = f"""
    if (split_id == 0u && active_sq) {{
        const uint sink_b = (SINK_B_SZ == 1u) ? 0u : b_idx;
        const uint hot_b  = (HOT_B_SZ == 1u) ? 0u : b_idx;
        const size_t sink_h_base = (size_t(sink_b) * H_KV + kv_h) * size_t(n_sinks_p) * 256u;
        const size_t hot_h_base  = (size_t(hot_b) * H_KV + kv_h) * size_t(n_hot_p) * 256u;
{_emit_bf16_loop("Ksink", "Vsink", "sink_start", "sink_end", "sink_h_base")}
{_emit_bf16_loop("Khot", "Vhot", "hot_start", "hot_end", "hot_h_base")}
    }}
        """

    reduce_and_store = _emit_reduce_and_store(
        head_dim=head_dim,
        gqa_tile=gqa_tile,
        sg_q=sg_q,
        sg_t=sg_t,
        direct_out=direct_out,
        return_lse=return_lse,
        lane_zero_expr="lane == 0u",
        writer_guard_extra="",
    )
    valid_q_expr = _emit_valid_range_code(has_sink_hot, has_ragged)
    k_unroll = "#pragma unroll\n                " if block_t <= 8 else ""
    kw_init_extra = "" if k_bits == 3 else " + k_w_lane"

    source = f"""
    const uint B_SZ       = params[0];
    const uint H_Q        = params[1];
    const uint H_KV       = params[2];
    const uint S_LEN      = params[3];
    const uint L_LEN      = params[4];
    const uint NUM_SPLITS = params[5];
    const uint N_GQA_T    = params[6];
    const uint N_SQ_T     = params[7];
    const uint is_causal  = params[8];
    const uint KV_B_SZ    = params[11];
    const uint SINK_B_SZ  = params[12];
    const uint HOT_B_SZ   = params[13];
    const float scale_log2e = fparams[0];
    (void)B_SZ; (void)SINK_B_SZ; (void)HOT_B_SZ;

    const uint lane = thread_index_in_simdgroup;
    const uint lane_bt = lane & {bt_mask}u;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_q = sg % {sg_q}u;
    const uint sg_t = sg / {sg_q}u;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint z_id = threadgroup_position_in_grid.z;

    const uint sq_tile  = z_id % N_SQ_T;
    const uint tmp1     = z_id / N_SQ_T;
    const uint gqa_tile = tmp1 % N_GQA_T;
    const uint tmp2     = tmp1 / N_GQA_T;
    const uint kv_h     = tmp2 % H_KV;
    const uint b_idx    = tmp2 / H_KV;
    const uint kv_b     = (KV_B_SZ == 1u) ? 0u : b_idx;

    const uint sq = sq_tile * {sg_q}u + sg_q;
    const bool active_sq = (sq < S_LEN);
    const uint sq_clamped = active_sq ? sq : 0u;
    const uint gqa_tot = H_Q / H_KV;
    const uint q_h0 = kv_h * gqa_tot + gqa_tile * {gqa_tile}u;

    const uint d0 = lane * 8u;
    const uint grp = lane >> 3u;
    {k_setup}
    {v_setup}

    const size_t kw_h_base   = size_t(kv_b) * size_t(Kw_strides[0]) + size_t(kv_h) * size_t(Kw_strides[1]);
    const size_t kw_t_stride = size_t(Kw_strides[2]);
    const size_t ks_h_base   = size_t(kv_b) * size_t(Ks_strides[0]) + size_t(kv_h) * size_t(Ks_strides[1]);
    const size_t ks_t_stride = size_t(Ks_strides[2]);
    const size_t kb_h_base   = size_t(kv_b) * size_t(Kb_strides[0]) + size_t(kv_h) * size_t(Kb_strides[1]);
    const size_t kb_t_stride = size_t(Kb_strides[2]);

    const size_t vw_h_base   = size_t(kv_b) * size_t(Vw_strides[0]) + size_t(kv_h) * size_t(Vw_strides[1]);
    const size_t vw_t_stride = size_t(Vw_strides[2]);
    const size_t vs_h_base   = size_t(kv_b) * size_t(Vs_strides[0]) + size_t(kv_h) * size_t(Vs_strides[1]);
    const size_t vs_t_stride = size_t(Vs_strides[2]);
    const size_t vb_h_base   = size_t(kv_b) * size_t(Vb_strides[0]) + size_t(kv_h) * size_t(Vb_strides[1]);
    const size_t vb_t_stride = size_t(Vb_strides[2]);

{q_load_block}
{state_decls}
{valid_q_expr}

    const uint valid_q_span = (valid_q_end > valid_q_start) ? (valid_q_end - valid_q_start) : 0u;
    const uint n_blocks_all = (valid_q_span + {block_t}u - 1u) / {block_t}u;
    const uint blk_chunk = (n_blocks_all + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint b_start = split_id * blk_chunk;
    const uint b_end = min(b_start + blk_chunk, n_blocks_all);

    if (active_sq) {{
        for (uint bi = b_start + sg_t; bi < b_end; bi += {sg_t}u) {{
            const uint tok0 = valid_q_start + bi * {block_t}u;
            if (tok0 >= valid_q_end) break;
            if (tok0 + {block_t}u <= valid_q_end) {{
{s_lane_decls}
                size_t ks_off = ks_h_base + size_t(tok0) * ks_t_stride + grp;
                size_t kb_off = kb_h_base + size_t(tok0) * kb_t_stride + grp;
                size_t kw_off = kw_h_base + size_t(tok0) * kw_t_stride{kw_init_extra};
                {k_unroll}for (uint r = 0u; r < {block_t}u; ++r) {{
{_emit_score_tok("tok", "r", "                    ", use_inc=True)}
                }}
{_emit_block_softmax_and_v(False, "                ")}
            }} else {{
                const uint valid_n = valid_q_end - tok0;
{s_lane_decls}
                for (uint r = 0u; r < valid_n; ++r) {{
                    const uint tok = tok0 + r;
{_emit_score_tok("tok", "r", "                    ", use_inc=False)}
                }}
{_emit_block_softmax_and_v(True, "                ")}
            }}
        }}
    }}

{sink_hot_code}
{reduce_and_store}
    """

    in_names = ["Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb", "params", "fparams"]
    if has_sink_hot:
        in_names.extend(["Ksink", "Vsink", "Khot", "Vhot"])
    if has_ragged:
        in_names.extend(["RStarts", "REnds", "RHotLens"])

    if direct_out:
        out_names = ["out", "lse"] if return_lse else ["out"]
    else:
        out_names = ["o_out", "m_out", "l_out"]

    return mx.fast.metal_kernel(
        name=(
            f"fast_shared_kv_flash_dec_d256_k{k_bits}_v{v_bits}_gt{gqa_tile}"
            f"_sq{sg_q}_st{sg_t}_bt{block_t}_sh{int(has_sink_hot)}"
            f"_rg{int(has_ragged)}_do{int(direct_out)}_lse{int(return_lse)}"
        ),
        input_names=in_names,
        output_names=out_names,
        source=source,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=256)
def _build_flash_decode_d128_2tok_kernel(
    k_bits: int,
    v_bits: int,
    gqa_tile: int,
    sg_q: int,
    sg_t: int,
    has_sink_hot: bool,
    has_ragged: bool = False,
    direct_out: bool = False,
    return_lse: bool = False,
) -> Any:
    """2-Token-Per-SIMD `D=128` FlashDecoding (`hw=0` even tok, `hw=1` odd tok; 16 lanes x 8 elems)."""
    k_center, k_smult = _center_and_scale_mult(k_bits)
    v_center, v_smult = _center_and_scale_mult(v_bits)

    def _setup_sl(bits: int, prefix: str) -> str:
        return re.sub(r"\blane\b", "sl", _unpack_setup_code(256, bits, prefix))

    k_setup = _setup_sl(k_bits, "k")
    v_setup = _setup_sl(v_bits, "v")

    q_decl_l: list[str] = []
    for g in range(gqa_tile):
        q_decl_l.append(f"    half4 q0_{g} = half4(0.0h), q1_{g} = half4(0.0h);")
        q_decl_l.append(f"    float qsum_{g} = 0.0f;")
    q_decl_l.append("    if (active_sq) {")
    for g in range(gqa_tile):
        q_decl_l.append(
            f"        const size_t qb_{g} = ((size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq) * 128u + d0;"
        )
        q_decl_l.append(
            f"        float4 qf0_{g} = float4(float(Q[qb_{g}+0u]), float(Q[qb_{g}+1u]), float(Q[qb_{g}+2u]), float(Q[qb_{g}+3u]));"
        )
        q_decl_l.append(
            f"        float4 qf1_{g} = float4(float(Q[qb_{g}+4u]), float(Q[qb_{g}+5u]), float(Q[qb_{g}+6u]), float(Q[qb_{g}+7u]));"
        )
        q_decl_l.append(f"        q0_{g} = half4(qf0_{g}); q1_{g} = half4(qf1_{g});")
        q_decl_l.append(
            f"        qsum_{g} = ((qf0_{g}.x + qf0_{g}.y) + (qf0_{g}.z + qf0_{g}.w)) + ((qf1_{g}.x + qf1_{g}.y) + (qf1_{g}.z + qf1_{g}.w));"
        )
    q_decl_l.append("    }")
    q_load_block = "\n".join(q_decl_l)

    state_l: list[str] = []
    for g in range(gqa_tile):
        state_l.append(f"    float m_{g} = -1e38f, l_{g} = 0.0f;")
        state_l.append(f"    float4 o0_{g} = float4(0.0f), o1_{g} = float4(0.0f);")
    state_decls = "\n".join(state_l)

    def _emit_score_pair(tok_var: str, r_var: str, ok_cond: str | None, indent: str, *, use_inc: bool = False) -> str:
        if use_inc:
            k_load = _unpack_load_half4_off(
                256,
                k_bits,
                arr_w="Kw",
                off_var="kw_off",
                prefix="k",
                out_var="kh",
                indent=indent,
            )
            ls = [
                f"{indent}const float ks_raw = float(Ks[ks_off]);",
                f"{indent}const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[kb_off]));",
                f"{indent}const float ks_eff = ks_raw * {k_smult:.1f}f;",
                k_load,
                f"{indent}ks_off += ks_t_stride2; kb_off += kb_t_stride2; kw_off += kw_t_stride2;",
            ]
        else:
            k_load = _unpack_load_half4(
                256,
                k_bits,
                arr_w="Kw",
                h_base="kw_h_base",
                t_expr=tok_var,
                t_stride="kw_t_stride",
                prefix="k",
                out_var="kh",
                indent=indent,
            )
            ls = [
                f"{indent}const float ks_raw = float(Ks[ks_h_base + size_t({tok_var}) * ks_t_stride + grp]);",
                f"{indent}const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[kb_h_base + size_t({tok_var}) * kb_t_stride + grp]));",
                f"{indent}const float ks_eff = ks_raw * {k_smult:.1f}f;",
                k_load,
            ]
        for g in range(gqa_tile):
            ls.append(f"{indent}half4 dp_{g} = metal::fma(q1_{g}, kh1, q0_{g} * kh0);")
            ls.append(f"{indent}float kd_{g} = (float(dp_{g}.x) + float(dp_{g}.y)) + (float(dp_{g}.z) + float(dp_{g}.w));")
            ls.append(f"{indent}float sc_{g} = metal::fma(kd_{g}, ks_eff, kb_c * qsum_{g});")
            ls.append(f"{indent}sc_{g} += simd_shuffle_xor(sc_{g}, 1);")
            ls.append(f"{indent}sc_{g} += simd_shuffle_xor(sc_{g}, 2);")
            ls.append(f"{indent}sc_{g} += simd_shuffle_xor(sc_{g}, 4);")
            ls.append(f"{indent}sc_{g} += simd_shuffle_xor(sc_{g}, 8);")
            ls.append(f"{indent}sc_{g} *= scale_log2e;")
            cond = f"sl == {r_var}" if ok_cond is None else f"(sl == {r_var} && {ok_cond})"
            ls.append(f"{indent}if ({cond}) s_lane_{g} = sc_{g};")
        return "\n".join(ls)

    def _emit_block32_v(is_partial: bool, indent: str) -> str:
        ls: list[str] = []
        for g in range(gqa_tile):
            ls.append(f"{indent}float mb_{g} = s_lane_{g};")
            ls.append(_emit_butterfly_max(f"mb_{g}", 32, indent))
            ls.append(f"{indent}float m_new_{g} = (l_{g} > 0.0f) ? metal::max(m_{g}, mb_{g}) : mb_{g};")
            ls.append(f"{indent}float beta_{g} = metal::exp2(mb_{g} - m_new_{g});")
            ls.append(f"{indent}if (l_{g} == 0.0f || mb_{g} > m_{g}) {{")
            ls.append(f"{indent}    float alpha = (l_{g} > 0.0f) ? metal::exp2(m_{g} - m_new_{g}) : 0.0f;")
            ls.append(f"{indent}    m_{g} = m_new_{g}; l_{g} *= alpha; o0_{g} *= alpha; o1_{g} *= alpha;")
            ls.append(f"{indent}}}")
            if is_partial:
                ls.append(f"{indent}float p_loc_{g} = ((((sl << 1) | hw) < valid_n) ? metal::exp2(s_lane_{g} - mb_{g}) : 0.0f);")
            else:
                ls.append(f"{indent}float p_loc_{g} = metal::exp2(s_lane_{g} - mb_{g});")
            ls.append(f"{indent}float lb_{g} = p_loc_{g};")
            ls.append(_emit_butterfly_sum(f"lb_{g}", 32, indent))
            ls.append(f"{indent}l_{g} = metal::fma(lb_{g}, beta_{g}, l_{g});")

        for g in range(gqa_tile):
            ls.append(f"{indent}half4 ob0_{g} = half4(0.0h), ob1_{g} = half4(0.0h); float pb_blk_{g} = 0.0f;")

        if not is_partial:
            vw_init_extra = "" if v_bits == 3 else " + v_w_lane"
            ls.append(f"{indent}size_t vs_off = vs_h_base + size_t(tok0 + hw) * vs_t_stride + grp;")
            ls.append(f"{indent}size_t vb_off = vb_h_base + size_t(tok0 + hw) * vb_t_stride + grp;")
            ls.append(f"{indent}size_t vw_off = vw_h_base + size_t(tok0 + hw) * vw_t_stride{vw_init_extra};")

        if is_partial:
            ls.append(f"{indent}for (uint r = 0u; r < n_pairs; ++r) {{")
            ls.append(f"{indent}    const uint raw_tok = tok0 + (r << 1) + hw;")
            ls.append(f"{indent}    const uint tok = (raw_tok < valid_q_end) ? raw_tok : tok0;")
            ls.append(f"{indent}    const float vs_raw = float(Vs[vs_h_base + size_t(tok) * vs_t_stride + grp]);")
            ls.append(f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[vb_h_base + size_t(tok) * vb_t_stride + grp]));")
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            ls.append(
                _unpack_load_half4(
                    256,
                    v_bits,
                    arr_w="Vw",
                    h_base="vw_h_base",
                    t_expr="tok",
                    t_stride="vw_t_stride",
                    prefix="v",
                    out_var="vh",
                    indent=indent + "    ",
                )
            )
        else:
            ls.append(f"{indent}for (uint r = 0u; r < 16u; ++r) {{")
            ls.append(f"{indent}    const float vs_raw = float(Vs[vs_off]);")
            ls.append(f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[vb_off]));")
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            ls.append(
                _unpack_load_half4_off(
                    256,
                    v_bits,
                    arr_w="Vw",
                    off_var="vw_off",
                    prefix="v",
                    out_var="vh",
                    indent=indent + "    ",
                )
            )
            ls.append(f"{indent}    vs_off += vs_t_stride2; vb_off += vb_t_stride2; vw_off += vw_t_stride2;")
        for g in range(gqa_tile):
            # Eliminate AGX 32-cyc lane-divergent SHUFFLE_RANDOM_DIFF32 via constant-lane broadcast + rotate_down (`fs-ecqs`).
            ls.append(f"{indent}    const float pv0_{g} = simd_broadcast(p_loc_{g}, 0u);")
            ls.append(f"{indent}    const float pv1_{g} = simd_broadcast(p_loc_{g}, 16u);")
            ls.append(f"{indent}    const float pv_{g} = select(pv0_{g}, pv1_{g}, hw != 0u);")
            ls.append(f"{indent}    p_loc_{g} = simd_shuffle_rotate_down(p_loc_{g}, 1u);")
            ls.append(f"{indent}    pb_blk_{g} = metal::fma(pv_{g}, vb_c, pb_blk_{g});")
            ls.append(f"{indent}    const half ps_{g} = half(pv_{g} * vs_eff);")
            ls.append(f"{indent}    ob0_{g} = metal::fma(half4(ps_{g}), vh0, ob0_{g});")
            ls.append(f"{indent}    ob1_{g} = metal::fma(half4(ps_{g}), vh1, ob1_{g});")
        ls.append(f"{indent}}}")

        for g in range(gqa_tile):
            ls.append(f"{indent}o0_{g} = metal::fma(float4(ob0_{g}) + pb_blk_{g}, beta_{g}, o0_{g});")
            ls.append(f"{indent}o1_{g} = metal::fma(float4(ob1_{g}) + pb_blk_{g}, beta_{g}, o1_{g});")
        return "\n".join(ls)

    hw_combine_l: list[str] = []
    for g in range(gqa_tile):
        hw_combine_l.append(
            f"    o0_{g} += float4(simd_shuffle_xor(o0_{g}.x, 16), simd_shuffle_xor(o0_{g}.y, 16), "
            f"simd_shuffle_xor(o0_{g}.z, 16), simd_shuffle_xor(o0_{g}.w, 16));"
        )
        hw_combine_l.append(
            f"    o1_{g} += float4(simd_shuffle_xor(o1_{g}.x, 16), simd_shuffle_xor(o1_{g}.y, 16), "
            f"simd_shuffle_xor(o1_{g}.z, 16), simd_shuffle_xor(o1_{g}.w, 16));"
        )
    hw_combine = "\n".join(hw_combine_l)

    sink_hot_code = ""
    if has_sink_hot:
        def _emit_bf16_16(k_name: str, v_name: str, start_var: str, end_var: str, base_var: str) -> str:
            ls = [
                f"        for (uint tok = {start_var} + sg_t; tok < {end_var}; tok += {sg_t}u) {{",
                f"            const size_t tb = {base_var} + size_t(tok) * 128u + d0;",
                f"            const float4 kf0 = float4(float({k_name}[tb+0u]), float({k_name}[tb+1u]), float({k_name}[tb+2u]), float({k_name}[tb+3u]));",
                f"            const float4 kf1 = float4(float({k_name}[tb+4u]), float({k_name}[tb+5u]), float({k_name}[tb+6u]), float({k_name}[tb+7u]));",
            ]
            for g in range(gqa_tile):
                ls.append(f"            float4 dp_{g} = metal::fma(float4(q1_{g}), kf1, float4(q0_{g}) * kf0);")
                ls.append(f"            float sc_{g} = (dp_{g}.x + dp_{g}.y) + (dp_{g}.z + dp_{g}.w);")
                ls.append(f"            sc_{g} += simd_shuffle_xor(sc_{g}, 1); sc_{g} += simd_shuffle_xor(sc_{g}, 2);")
                ls.append(f"            sc_{g} += simd_shuffle_xor(sc_{g}, 4); sc_{g} += simd_shuffle_xor(sc_{g}, 8);")
                ls.append(f"            sc_{g} *= scale_log2e;")
            ls.append(f"            const float4 vf0 = float4(float({v_name}[tb+0u]), float({v_name}[tb+1u]), float({v_name}[tb+2u]), float({v_name}[tb+3u]));")
            ls.append(f"            const float4 vf1 = float4(float({v_name}[tb+4u]), float({v_name}[tb+5u]), float({v_name}[tb+6u]), float({v_name}[tb+7u]));")
            for g in range(gqa_tile):
                ls.append(f"            float m_new_{g} = (l_{g} > 0.0f) ? metal::max(m_{g}, sc_{g}) : sc_{g};")
                ls.append(f"            float alpha_{g} = (l_{g} > 0.0f) ? metal::exp2(m_{g} - m_new_{g}) : 0.0f;")
                ls.append(f"            float pv_{g} = metal::exp2(sc_{g} - m_new_{g});")
                ls.append(f"            l_{g} = metal::fma(l_{g}, alpha_{g}, pv_{g}); m_{g} = m_new_{g};")
                ls.append(f"            o0_{g} = metal::fma(o0_{g}, alpha_{g}, pv_{g} * vf0);")
                ls.append(f"            o1_{g} = metal::fma(o1_{g}, alpha_{g}, pv_{g} * vf1);")
            ls.append("        }")
            return "\n".join(ls)

        sink_hot_code = f"""
    if (split_id == 0u && active_sq) {{
        const uint sink_b = (SINK_B_SZ == 1u) ? 0u : b_idx;
        const uint hot_b  = (HOT_B_SZ == 1u) ? 0u : b_idx;
        const size_t sink_h_base = (size_t(sink_b) * H_KV + kv_h) * size_t(n_sinks_p) * 128u;
        const size_t hot_h_base  = (size_t(hot_b) * H_KV + kv_h) * size_t(n_hot_p) * 128u;
{_emit_bf16_16("Ksink", "Vsink", "sink_start", "sink_end", "sink_h_base")}
{_emit_bf16_16("Khot", "Vhot", "hot_start", "hot_end", "hot_h_base")}
    }}
        """

    reduce_and_store = _emit_reduce_and_store(
        head_dim=128,
        gqa_tile=gqa_tile,
        sg_q=sg_q,
        sg_t=sg_t,
        direct_out=direct_out,
        return_lse=return_lse,
        lane_zero_expr="sl == 0u",
        writer_guard_extra=" && hw == 0u",
    )

    s_lane_decls = "\n".join(f"                float s_lane_{g} = -1e38f;" for g in range(gqa_tile))
    valid_q_expr = _emit_valid_range_code(has_sink_hot, has_ragged)
    kw_init_extra = "" if k_bits == 3 else " + k_w_lane"

    source = f"""
    const uint B_SZ       = params[0];
    const uint H_Q        = params[1];
    const uint H_KV       = params[2];
    const uint S_LEN      = params[3];
    const uint L_LEN      = params[4];
    const uint NUM_SPLITS = params[5];
    const uint N_GQA_T    = params[6];
    const uint N_SQ_T     = params[7];
    const uint is_causal  = params[8];
    const uint KV_B_SZ    = params[11];
    const uint SINK_B_SZ  = params[12];
    const uint HOT_B_SZ   = params[13];
    const float scale_log2e = fparams[0];
    (void)B_SZ; (void)SINK_B_SZ; (void)HOT_B_SZ;

    const uint lane = thread_index_in_simdgroup;
    const uint hw = lane >> 4;
    const uint sl = lane & 15u;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_q = sg % {sg_q}u;
    const uint sg_t = sg / {sg_q}u;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint z_id = threadgroup_position_in_grid.z;

    const uint sq_tile  = z_id % N_SQ_T;
    const uint tmp1     = z_id / N_SQ_T;
    const uint gqa_tile = tmp1 % N_GQA_T;
    const uint tmp2     = tmp1 / N_GQA_T;
    const uint kv_h     = tmp2 % H_KV;
    const uint b_idx    = tmp2 / H_KV;
    const uint kv_b     = (KV_B_SZ == 1u) ? 0u : b_idx;

    const uint sq = sq_tile * {sg_q}u + sg_q;
    const bool active_sq = (sq < S_LEN);
    const uint sq_clamped = active_sq ? sq : 0u;
    const uint gqa_tot = H_Q / H_KV;
    const uint q_h0 = kv_h * gqa_tot + gqa_tile * {gqa_tile}u;

    const uint d0 = sl * 8u;
    const uint grp = sl >> 3;
    {k_setup}
    {v_setup}

    const size_t kw_h_base   = size_t(kv_b) * size_t(Kw_strides[0]) + size_t(kv_h) * size_t(Kw_strides[1]);
    const size_t kw_t_stride = size_t(Kw_strides[2]);
    const size_t ks_h_base   = size_t(kv_b) * size_t(Ks_strides[0]) + size_t(kv_h) * size_t(Ks_strides[1]);
    const size_t ks_t_stride = size_t(Ks_strides[2]);
    const size_t kb_h_base   = size_t(kv_b) * size_t(Kb_strides[0]) + size_t(kv_h) * size_t(Kb_strides[1]);
    const size_t kb_t_stride = size_t(Kb_strides[2]);

    const size_t vw_h_base   = size_t(kv_b) * size_t(Vw_strides[0]) + size_t(kv_h) * size_t(Vw_strides[1]);
    const size_t vw_t_stride = size_t(Vw_strides[2]);
    const size_t vs_h_base   = size_t(kv_b) * size_t(Vs_strides[0]) + size_t(kv_h) * size_t(Vs_strides[1]);
    const size_t vs_t_stride = size_t(Vs_strides[2]);
    const size_t vb_h_base   = size_t(kv_b) * size_t(Vb_strides[0]) + size_t(kv_h) * size_t(Vb_strides[1]);
    const size_t vb_t_stride = size_t(Vb_strides[2]);
    const size_t kw_t_stride2 = kw_t_stride << 1;
    const size_t ks_t_stride2 = ks_t_stride << 1;
    const size_t kb_t_stride2 = kb_t_stride << 1;
    const size_t vw_t_stride2 = vw_t_stride << 1;
    const size_t vs_t_stride2 = vs_t_stride << 1;
    const size_t vb_t_stride2 = vb_t_stride << 1;

{q_load_block}
{state_decls}
{valid_q_expr}

    const uint valid_q_span = (valid_q_end > valid_q_start) ? (valid_q_end - valid_q_start) : 0u;
    const uint n_blocks_all = (valid_q_span + 31u) >> 5;
    const uint blk_chunk = (n_blocks_all + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint b_start = split_id * blk_chunk;
    const uint b_end = min(b_start + blk_chunk, n_blocks_all);

    if (active_sq) {{
        for (uint bi = b_start + sg_t; bi < b_end; bi += {sg_t}u) {{
            const uint tok0 = valid_q_start + (bi << 5);
            if (tok0 >= valid_q_end) break;
            if (tok0 + 32u <= valid_q_end) {{
{s_lane_decls}
                size_t ks_off = ks_h_base + size_t(tok0 + hw) * ks_t_stride + grp;
                size_t kb_off = kb_h_base + size_t(tok0 + hw) * kb_t_stride + grp;
                size_t kw_off = kw_h_base + size_t(tok0 + hw) * kw_t_stride{kw_init_extra};
                for (uint r = 0u; r < 16u; ++r) {{
{_emit_score_pair("tok", "r", None, "                    ", use_inc=True)}
                }}
{_emit_block32_v(False, "                ")}
            }} else {{
                const uint valid_n = valid_q_end - tok0;
                const uint n_pairs = (valid_n + 1u) >> 1;
{s_lane_decls}
                for (uint r = 0u; r < n_pairs; ++r) {{
                    const uint raw_tok = tok0 + (r << 1) + hw;
                    const bool t_ok = (raw_tok < valid_q_end);
                    const uint tok = t_ok ? raw_tok : tok0;
{_emit_score_pair("tok", "r", "t_ok", "                    ", use_inc=False)}
                }}
{_emit_block32_v(True, "                ")}
            }}
        }}
    }}

{hw_combine}
{sink_hot_code}
{reduce_and_store}
    """

    in_names = ["Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb", "params", "fparams"]
    if has_sink_hot:
        in_names.extend(["Ksink", "Vsink", "Khot", "Vhot"])
    if has_ragged:
        in_names.extend(["RStarts", "REnds", "RHotLens"])

    if direct_out:
        out_names = ["out", "lse"] if return_lse else ["out"]
    else:
        out_names = ["o_out", "m_out", "l_out"]

    return mx.fast.metal_kernel(
        name=(
            f"fast_shared_kv_flash_dec_d128_2tok_k{k_bits}_v{v_bits}_gt{gqa_tile}"
            f"_sq{sg_q}_st{sg_t}_sh{int(has_sink_hot)}"
            f"_rg{int(has_ragged)}_do{int(direct_out)}_lse{int(return_lse)}"
        ),
        input_names=in_names,
        output_names=out_names,
        source=source,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=128)
def _build_splitk_reduce_exp2_kernel(head_dim: int, num_splits: int, return_lse: bool = False) -> Any:
    elems = head_dim // 32
    lse_store = (
        "    if (lane == 0u) { lse[row] = (l_tot > 0.0f) ? (m_all + metal::log2(l_tot)) : -1e38f; }\n"
        if return_lse
        else ""
    )
    source = f"""
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint d0 = lane * {elems}u;

    const size_t base_ml = size_t(row) * {num_splits}u;
    float m_all = -1e38f;
    #pragma unroll
    for (uint s = 0u; s < {num_splits}u; ++s) {{
        if (l_part[base_ml + s] > 0.0f) {{
            m_all = metal::max(m_all, m_part[base_ml + s]);
        }}
    }}

    float w_s[{num_splits}];
    float l_tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < {num_splits}u; ++s) {{
        float ls = l_part[base_ml + s];
        float ws = (ls > 0.0f) ? metal::exp2(m_part[base_ml + s] - m_all) : 0.0f;
        w_s[s] = ws;
        l_tot += ls * ws;
    }}
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
{lse_store}
    float acc[{elems}];
    #pragma unroll
    for (uint i = 0u; i < {elems}u; ++i) acc[i] = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < {num_splits}u; ++s) {{
        float ws = w_s[s];
        if (ws == 0.0f) continue;
        const size_t ob = (base_ml + s) * {head_dim}u + d0;
        #pragma unroll
        for (uint i = 0u; i < {elems}u; ++i) {{
            acc[i] = metal::fma(o_part[ob + i], ws, acc[i]);
        }}
    }}

    const size_t out_b = size_t(row) * {head_dim}u + d0;
    #pragma unroll
    for (uint i = 0u; i < {elems}u; ++i) {{
        out[out_b + i] = T(acc[i] * inv_l);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"fast_shared_kv_flash_dec_reduce_exp2_d{head_dim}_sp{num_splits}_lse{int(return_lse)}",
        input_names=["o_part", "m_part", "l_part"],
        output_names=["out", "lse"] if return_lse else ["out"],
        source=source,
        ensure_row_contiguous=True,
    )


@partial(mx.compile, shapeless=True)
def _merge_attention_lse_log2_compiled(
    out1: mx.array,
    lse1_f: mx.array,
    out2: mx.array,
    lse2_f: mx.array,
) -> mx.array:
    zero_f = mx.array([0.0], dtype=mx.float32)  # guard: allow-fp32
    eps_f = mx.array([1e-38], dtype=mx.float32)  # guard: allow-fp32
    ln2_f = mx.array([LN2], dtype=mx.float32)  # guard: allow-fp32
    m = mx.maximum(lse1_f, lse2_f)
    v1 = lse1_f > -1e30
    v2 = lse2_f > -1e30
    w1 = mx.where(v1, mx.exp(mx.where(v1, lse1_f - m, zero_f) * ln2_f), zero_f)
    w2 = mx.where(v2, mx.exp(mx.where(v2, lse2_f - m, zero_f) * ln2_f), zero_f)
    denom = w1 + w2
    inv_d = mx.where(denom > zero_f, 1.0 / mx.maximum(denom, eps_f), zero_f)
    return (out1.astype(mx.float32) * w1 + out2.astype(mx.float32) * w2) * inv_d  # guard: allow-fp32


def merge_attention_lse_log2(
    out1: mx.array,
    lse1: mx.array,
    out2: mx.array,
    lse2: mx.array,
    *,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Exact FP32 online-softmax base-2 LSE merge for 2-pass Hydragen shared-prefix + suffix attention."""
    target_dt = out1.dtype if out_dtype is None else out_dtype
    lse1_f = lse1.astype(mx.float32)  # guard: allow-fp32
    lse2_f = lse2.astype(mx.float32)  # guard: allow-fp32
    if lse1_f.ndim == out1.ndim - 1:
        lse1_f = mx.expand_dims(lse1_f, axis=-1)
    if lse2_f.ndim == out2.ndim - 1:
        lse2_f = mx.expand_dims(lse2_f, axis=-1)
    merged = _merge_attention_lse_log2_compiled(out1, lse1_f, out2, lse2_f)
    return merged.astype(target_dt)


def _validate_ragged_1d(arr: mx.array | Sequence[int] | None, b: int) -> bool:
    if arr is None:
        return True
    if isinstance(arr, mx.array):
        return arr.ndim == 1 and int(arr.shape[0]) == b
    return len(arr) == b


def _coerce_1d_uint32(arr: mx.array | Sequence[int] | None, b: int, default_val: int) -> mx.array:
    if arr is None:
        return mx.full((b,), int(default_val), dtype=mx.uint32)
    if isinstance(arr, mx.array):
        if arr.ndim != 1 or int(arr.shape[0]) != b:
            raise ValueError(f"Expected 1D array of length {b}, got shape {arr.shape}")
        return mx.contiguous(arr.astype(mx.uint32))
    if len(arr) != b:
        raise ValueError(f"Expected sequence of length {b}, got {len(arr)}")
    return mx.array([max(0, int(v)) for v in arr], dtype=mx.uint32)


def can_use_flash_decode_quant_gqa_metal(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    *,
    mask: str | mx.array | None = None,
    k_bits: int = 8,
    k_group_size: int = 64,
    v_bits: int = 8,
    v_group_size: int = 64,
    k_sink_bf16: mx.array | None = None,
    k_hot_bf16: mx.array | None = None,
    seq_lens: mx.array | Sequence[int] | None = None,
    row_starts: mx.array | Sequence[int] | None = None,
    row_ends: mx.array | Sequence[int] | None = None,
    row_hot_lens: mx.array | Sequence[int] | None = None,
    return_lse: bool = False,
) -> bool:
    """Return True iff `flash_decode_quant_gqa_metal` is parity-safe and throughput-beneficial."""
    del return_lse  # supported natively by both direct epilogue and Split-K reduce
    if kv_decode_metal_disabled():
        return False
    if not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
        return False
    if queries.ndim != 4 or q_keys[0].ndim != 4 or q_values[0].ndim != 4:
        return False
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return False
    if q_keys[1].dtype not in (mx.bfloat16, mx.float16) or q_values[1].dtype not in (mx.bfloat16, mx.float16):
        return False
    if k_group_size != 64 or v_group_size != 64:
        return False
    if k_bits not in (4, 8) or v_bits not in (3, 4, 8):
        return False
    if mask is not None and not (isinstance(mask, str) and mask == "causal"):
        return False
    if seq_lens is not None and row_ends is not None:
        return False

    b, h_q, s_len, d = map(int, queries.shape)
    if b <= 0 or d not in (128, 256) or not (1 <= s_len <= 8):
        return False
    kv_b = int(q_keys[0].shape[0])
    if kv_b not in (1, b) or int(q_values[0].shape[0]) != kv_b:
        return False
    h_kv = int(q_keys[0].shape[1])
    l_len = int(q_keys[0].shape[2])
    if h_kv <= 0 or h_q % h_kv != 0 or l_len <= 0:
        return False
    if int(q_values[0].shape[2]) != l_len:
        return False

    n_sinks = int(k_sink_bf16.shape[2]) if k_sink_bf16 is not None else 0
    n_hot = int(k_hot_bf16.shape[2]) if k_hot_bf16 is not None else 0
    if k_sink_bf16 is not None and n_sinks > 0 and int(k_sink_bf16.shape[0]) not in (1, b):
        return False
    if k_hot_bf16 is not None and n_hot > 0 and int(k_hot_bf16.shape[0]) not in (1, b):
        return False

    if not (
        _validate_ragged_1d(seq_lens, b)
        and _validate_ragged_1d(row_starts, b)
        and _validate_ragged_1d(row_ends, b)
        and _validate_ragged_1d(row_hot_lens, b)
    ):
        return False

    has_sink_hot = (n_sinks > 0) or (n_hot > 0)
    has_ragged = (
        seq_lens is not None
        or row_starts is not None
        or row_ends is not None
        or row_hot_lens is not None
    )
    if not has_ragged and (l_len + n_sinks + n_hot) < s_len:
        return False

    # Empirically calibrated dispatch gate (fs-1dob + fs-k7w2 M5 ABBA):
    # - D=256 wins unconditionally (2.08x @ 4K -> 3.33x @ 64K Q4; 3.87x Q8).
    # - D=128 GQA=8 Q4 @ B=1, L=4K was 0.91x vs MLX, so B < 4 stays gated to L>=8192, Q8, Sink+Hot, or ragged;
    #   B >= 4 uses direct NUM_SPLITS==1 epilogue (avoiding 2nd launch) and wins cleanly at L >= 2K/4K!
    if d == 128 and not (
        l_len >= 8192
        or k_bits == 8
        or has_sink_hot
        or has_ragged
        or (b >= DEFAULT_D128_BATCH_MIN_B and l_len >= DEFAULT_D128_BATCH_MIN_L)
    ):
        return False
    return True


def flash_decode_quant_gqa_metal(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    *,
    scale: float,
    mask: str | None = None,
    k_bits: int = 4,
    v_bits: int = 4,
    group_size: int = 64,
    k_sink_bf16: mx.array | None = None,
    v_sink_bf16: mx.array | None = None,
    k_hot_bf16: mx.array | None = None,
    v_hot_bf16: mx.array | None = None,
    seq_lens: mx.array | Sequence[int] | None = None,
    row_starts: mx.array | Sequence[int] | None = None,
    row_ends: mx.array | Sequence[int] | None = None,
    row_hot_lens: mx.array | Sequence[int] | None = None,
    return_lse: bool = False,
    num_splits: int | None = None,
    num_sg: int = 8,
    block_t: int = 16,
) -> mx.array | tuple[mx.array, mx.array]:
    """Single-pass Split-K GQA-sharing Metal FlashDecoding over packed `g64` quantized `(K_q, V_q)`.

    Supports:
      - Zero-copy `[1, H_kv, L_shared, ...]` shared-prefix KV broadcast across `B` queries.
      - Direct `NUM_SPLITS == 1` epilogue (single launch, zero FP32 intermediate scratch).
      - 1D per-slot ragged `seq_lens` / `row_starts` / `row_ends` / `row_hot_lens` (right-padding aware).
      - Optional `return_lse=True` returning `(out, lse_log2)` for 2-pass Hydragen merge.
    """
    if group_size != 64:
        raise ValueError(f"flash_decode_quant_gqa_metal requires group_size=64, got {group_size}")
    if seq_lens is not None and row_ends is not None:
        raise ValueError("Pass either seq_lens or row_ends, not both")
    b, h_q, s_len, d = map(int, queries.shape)
    if d not in (128, 256):
        raise ValueError(f"flash_decode_quant_gqa_metal requires head_dim in (128, 256), got {d}")
    kv_b = int(q_keys[0].shape[0])
    if kv_b not in (1, b) or int(q_values[0].shape[0]) != kv_b:
        raise ValueError(
            f"flash_decode_quant_gqa_metal requires KV batch dim 1 or {b}, "
            f"got K={kv_b}, V={int(q_values[0].shape[0])}"
        )
    h_kv = int(q_keys[0].shape[1])
    l_len = int(q_keys[0].shape[2])
    gqa = h_q // h_kv
    gqa_tile = _choose_gqa_tile(gqa)
    n_gqa_tiles = gqa // gqa_tile

    sg_q = 1 if s_len == 1 else min(s_len, 4)
    sg_t = max(1, int(num_sg) // sg_q)
    eff_sg = sg_q * sg_t
    n_sq_tiles = (s_len + sg_q - 1) // sg_q

    n_sinks = int(k_sink_bf16.shape[2]) if k_sink_bf16 is not None else 0
    n_hot = int(k_hot_bf16.shape[2]) if k_hot_bf16 is not None else 0
    has_sink_hot = (n_sinks > 0) or (n_hot > 0)
    sink_b = int(k_sink_bf16.shape[0]) if (k_sink_bf16 is not None and n_sinks > 0) else b
    hot_b = int(k_hot_bf16.shape[0]) if (k_hot_bf16 is not None and n_hot > 0) else b
    if n_sinks > 0 and sink_b not in (1, b):
        raise ValueError(f"k_sink_bf16 batch dim must be 1 or {b}, got {sink_b}")
    if n_hot > 0 and hot_b not in (1, b):
        raise ValueError(f"k_hot_bf16 batch dim must be 1 or {b}, got {hot_b}")

    k_sink_c: mx.array | None = None
    v_sink_c: mx.array | None = None
    k_hot_c: mx.array | None = None
    v_hot_c: mx.array | None = None
    if has_sink_hot:
        win_dt = queries.dtype
        if n_sinks > 0:
            assert k_sink_bf16 is not None and v_sink_bf16 is not None
            k_sink_c = mx.contiguous(k_sink_bf16)
            v_sink_c = mx.contiguous(v_sink_bf16)
        else:
            k_sink_c = mx.zeros((1,), dtype=win_dt)
            v_sink_c = mx.zeros((1,), dtype=win_dt)
        if n_hot > 0:
            assert k_hot_bf16 is not None and v_hot_bf16 is not None
            k_hot_c = mx.contiguous(k_hot_bf16)
            v_hot_c = mx.contiguous(v_hot_bf16)
        else:
            k_hot_c = mx.zeros((1,), dtype=win_dt)
            v_hot_c = mx.zeros((1,), dtype=win_dt)

    eff_row_ends = seq_lens if seq_lens is not None else row_ends
    has_ragged = (
        row_starts is not None
        or eff_row_ends is not None
        or row_hot_lens is not None
    )
    use_row_hot = 1 if (row_hot_lens is not None and has_sink_hot) else 0
    r_starts_u: mx.array | None = None
    r_ends_u: mx.array | None = None
    r_hot_u: mx.array | None = None
    if has_ragged:
        l_tot_max = n_sinks + l_len + n_hot
        r_starts_u = _coerce_1d_uint32(row_starts, b, 0)
        r_ends_u = _coerce_1d_uint32(eff_row_ends, b, l_tot_max)
        r_hot_u = _coerce_1d_uint32(row_hot_lens, b, n_hot)

    is_causal = 1 if (mask == "causal" and s_len > 1) else 0
    sp = (
        _choose_num_splits(b, h_kv, s_len, l_len, n_gqa_tiles=n_gqa_tiles, head_dim=d)
        if num_splits is None
        else max(1, int(num_splits))
    )
    direct_out = sp == 1

    q_c = mx.contiguous(queries)
    params = mx.array(
        [
            b,
            h_q,
            h_kv,
            s_len,
            l_len,
            sp,
            n_gqa_tiles,
            n_sq_tiles,
            is_causal,
            n_sinks,
            n_hot,
            kv_b,
            sink_b,
            hot_b,
            use_row_hot,
        ],
        dtype=mx.uint32,
    )
    fparams = mx.array([float(scale) * LOG2E], dtype=mx.float32)  # guard: allow-fp32

    if d == 128:
        kern = _build_flash_decode_d128_2tok_kernel(
            k_bits,
            v_bits,
            gqa_tile,
            sg_q,
            sg_t,
            has_sink_hot,
            has_ragged,
            direct_out,
            return_lse,
        )
    else:
        kern = _build_flash_decode_d256_kernel(
            k_bits,
            v_bits,
            gqa_tile,
            sg_q,
            sg_t,
            int(block_t),
            has_sink_hot,
            has_ragged,
            direct_out,
            return_lse,
        )

    inputs: list[mx.array] = [
        q_c,
        q_keys[0],
        q_keys[1],
        q_keys[2],
        q_values[0],
        q_values[1],
        q_values[2],
        params,
        fparams,
    ]
    if has_sink_hot:
        assert k_sink_c is not None and v_sink_c is not None and k_hot_c is not None and v_hot_c is not None
        inputs.extend([k_sink_c, v_sink_c, k_hot_c, v_hot_c])
    if has_ragged:
        assert r_starts_u is not None and r_ends_u is not None and r_hot_u is not None
        inputs.extend([r_starts_u, r_ends_u, r_hot_u])

    rows = b * h_q * s_len
    z_grid = b * h_kv * n_gqa_tiles * n_sq_tiles
    if direct_out:
        if return_lse:
            out, lse = kern(  # guard: allow-fp32
                inputs=inputs,
                template=[("T", queries.dtype)],
                output_shapes=[(b, h_q, s_len, d), (b, h_q, s_len, 1)],
                output_dtypes=[queries.dtype, mx.float32],
                grid=(32, eff_sg, z_grid),
                threadgroup=(32, eff_sg, 1),
            )
            return out, lse
        (out,) = kern(
            inputs=inputs,
            template=[("T", queries.dtype)],
            output_shapes=[(b, h_q, s_len, d)],
            output_dtypes=[queries.dtype],
            grid=(32, eff_sg, z_grid),
            threadgroup=(32, eff_sg, 1),
        )
        return out

    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(rows, sp, d), (rows, sp), (rows, sp)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, eff_sg * sp, z_grid),
        threadgroup=(32, eff_sg, 1),
    )

    red = _build_splitk_reduce_exp2_kernel(d, sp, return_lse)
    if return_lse:
        out, lse = red(  # guard: allow-fp32
            inputs=[o_part, m_part, l_part],
            template=[("T", queries.dtype)],
            output_shapes=[(b, h_q, s_len, d), (b, h_q, s_len, 1)],
            output_dtypes=[queries.dtype, mx.float32],
            grid=(32, rows, 1),
            threadgroup=(32, 1, 1),
        )
        return out, lse
    (out,) = red(
        inputs=[o_part, m_part, l_part],
        template=[("T", queries.dtype)],
        output_shapes=[(b, h_q, s_len, d)],
        output_dtypes=[queries.dtype],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
    )
    return out
