"""Zero-dequant Split-K GQA-sharing Metal FlashDecoding for packed quantized KV caches (`fs-1dob`, `fs-k7w2`, `fs-700o`).

Implements single-pass `Q @ K_q^T -> online softmax -> probs @ V_q` directly over packed
`group_size=64` affine quantized KV caches (`k_bits in {4, 8}`, `v_bits in {3, 4, 8}`) with:
  - Zero `[B, H_q, s_len, L]` scores/probs DRAM roundtrip
  - Zero-spill (`0 B` Apple9 Mach-O field-14) GQA head sharing (`gqa_tile <= 4`) on `D=128/256`:
      * `D=256` (`gt in {3, 4}`): Phase-Reload bank-free `half2 sh_q` (hoisted per K-block, dead
        before V-loop) + `n_reg_o=1` / bank-free SoA `sh_o_acc` (`15.1 KiB < 16 KiB` at `sg_t=4`,
        doubling concurrent TGs/core on Apple9) + hardware `simd_sum` + direct `constant` strides
      * `D=128` (`gt == 4`): 4-Head Transpose-Folded Butterfly (`16 -> 5` shuffles/2-tok in K-loop,
        `40 -> 6` softmax shuffles, `4 -> 1` V-loop `rotate_down`, scalar `(m_cur, l_cur)`) +
        Phase-Reload `half2 sh_q` + per-block `hw_combine` into `sh_o_acc` (`9.6 KiB << 16 KiB`)
      * Scalarized epilogue & Stage-2 Split-K reduction (zero `w_sg[]` / `w_s[]` / `acc[]` C-arrays)
  - Centered Magic Bit-OR IEEE-FP16 unpacking (`0x6400 | nib`, zero-shift `uchar4` `0x5400 | byte`) & branchless `Q3`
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
import operator
import os
import re
from typing import Any

import mlx.core as mx

LOG2E: float = 1.4426950408889634
LN2: float = 0.6931471805599453
DEFAULT_D128_BATCH_MIN_B: int = 4
DEFAULT_D128_BATCH_MIN_L: int = 2048
_MAX_TG_SRAM_BYTES: int = 32768
_MAX_TG_SIMDGPS: int = 32
_VALID_D256_BLOCK_T: tuple[int, ...] = (1, 2, 4, 8, 16, 32)

_S_KW_B = "(size_t(kv_b) * size_t(Kw_strides[0]) + size_t(kv_h) * size_t(Kw_strides[1]))"
_S_KW_T = "size_t(Kw_strides[2])"
_S_KS_B = "(size_t(kv_b) * size_t(Ks_strides[0]) + size_t(kv_h) * size_t(Ks_strides[1]))"
_S_KS_T = "size_t(Ks_strides[2])"
_S_KB_B = "(size_t(kv_b) * size_t(Kb_strides[0]) + size_t(kv_h) * size_t(Kb_strides[1]))"
_S_KB_T = "size_t(Kb_strides[2])"
_S_VW_B = "(size_t(kv_b) * size_t(Vw_strides[0]) + size_t(kv_h) * size_t(Vw_strides[1]))"
_S_VW_T = "size_t(Vw_strides[2])"
_S_VS_B = "(size_t(kv_b) * size_t(Vs_strides[0]) + size_t(kv_h) * size_t(Vs_strides[1]))"
_S_VS_T = "size_t(Vs_strides[2])"
_S_VB_B = "(size_t(kv_b) * size_t(Vb_strides[0]) + size_t(kv_h) * size_t(Vb_strides[1]))"
_S_VB_T = "size_t(Vb_strides[2])"


def kv_decode_metal_disabled() -> bool:
    """Return True if `FAST_SILICON_DISABLE_KV_DECODE_METAL` is set to a truthy value."""
    val = os.environ.get("FAST_SILICON_DISABLE_KV_DECODE_METAL", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _choose_gqa_tile(gqa: int) -> int:
    """Select GQA head-sharing tile dividing `gqa` (`<= 4`; spill-free via Phase-Reload / Transpose-Fold)."""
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
        lines.append(f"{indent}const half4 {out_var}0 = as_type<half4>(ushort4(as_type<uchar4>({arr_w}[{prefix}_off])) | ushort4(0x5400u)) - half4(72.0h);")
        lines.append(f"{indent}const half4 {out_var}1 = as_type<half4>(ushort4(as_type<uchar4>({arr_w}[{prefix}_off + 1u])) | ushort4(0x5400u)) - half4(72.0h);")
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
        lines.append(f"{indent}const half4 {out_var}0 = as_type<half4>(ushort4(as_type<uchar4>({arr_w}[{off_var}])) | ushort4(0x5400u)) - half4(72.0h);")
        lines.append(f"{indent}const half4 {out_var}1 = as_type<half4>(ushort4(as_type<uchar4>({arr_w}[{off_var} + 1u])) | ushort4(0x5400u)) - half4(72.0h);")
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
    num_sg: int = 8,
    block_t: int = 32,
) -> int:
    """Adaptive Split-K selector maximizing Apple Silicon GPU occupancy.

    - Preserves `sp == 1` direct epilogue when `base_tgs >= 64` at `L <= 4096` (e.g. `B >= 8..32`
      on `D=128`, eliminating Stage-2 reduce launch & FP32 scratch roundtrip) and `sp == 2` at `B == 4`.
    - For zero-spill `num_sg <= 4` kernels (`gqa_tile >= 3`), targets `1024` active simdgroups
      (`target = 256` TGs, `max_sp = 64`) at `L > 4096` and `128` TGs at low-`B` `L <= 4096` so
      4-SG threadgroups maintain full occupancy across all GPU cores.
    """
    del head_dim
    if l_len <= 128:
        return 1
    base_tgs = b * h_kv * n_gqa_tiles * max(1, (s_len + 3) // 4)
    if num_sg <= 4:
        if l_len <= 1024:
            target = 64 if base_tgs < 32 else 32
        elif l_len <= 4096:
            target = 128 if base_tgs < 32 else 64
        else:
            target = 256
        max_sp = 64
        min_toks = max(64, int(num_sg) * int(block_t))
    else:
        if l_len <= 1024:
            target = 32
        elif l_len <= 4096:
            target = 64
        else:
            target = 128
        max_sp = 32
        min_toks = 64
    splits = max(1, target // max(1, base_tgs))
    for p in (1, 2, 4, 8, 16, 32, 64):
        if p > max_sp:
            splits = max_sp
            break
        if splits <= p:
            splits = p
            break
    else:
        splits = max_sp
    while splits > 1 and (l_len // splits) < min_toks:
        splits //= 2
    return splits


def _estimate_tg_sram_bytes(
    *,
    head_dim: int,
    gqa_tile: int,
    v_bits: int,
    sg_q: int,
    sg_t: int,
) -> int:
    """Return exact static threadgroup SRAM bytes matching `_build_flash_decode_d{128,256}_kernel`."""
    num_sg = sg_q * sg_t
    if head_dim == 256:
        use_sh_q = gqa_tile >= 2
        n_reg_o = (
            gqa_tile
            if (gqa_tile <= 2 and not (gqa_tile == 2 and v_bits == 3))
            else (0 if (gqa_tile == 4 and sg_q > 1) else 1)
        )
        n_sh_o = gqa_tile - n_reg_o
        total = 0
        if use_sh_q:
            total += sg_q * gqa_tile * (128 * 4 + 32 * 4)
        if n_sh_o > 0:
            total += num_sg * (n_sh_o * 256 * 4 + gqa_tile * 16)
        elif sg_t > 1:
            total += num_sg * (256 * 4 + 8)
        return total

    if gqa_tile == 4:
        total = sg_q * 4 * (64 * 4 + 16 * 4) + num_sg * (4 * 128 * 4)
        if sg_t > 1:
            total += num_sg * (8 * 4)
        return total

    use_sh_q = gqa_tile >= 2
    use_sh_o_acc = gqa_tile == 3 or (gqa_tile == 2 and v_bits == 3)
    total = 0
    if use_sh_q:
        total += sg_q * gqa_tile * (64 * 4 + 16 * 4)
    if use_sh_o_acc:
        total += num_sg * (gqa_tile * 128 * 4 + gqa_tile * 16)
    elif sg_t > 1:
        total += num_sg * (128 * 4 + 8)
    return total


def _require_int_param(val: Any, name: str) -> int:
    """Validate an integral integer-index parameter, rejecting `bool`, `np.bool_`, floats, and strings."""
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        raise ValueError(f"{name} must be an integer, got {type(val).__name__} ({val!r})")
    try:
        return operator.index(val)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, got {type(val).__name__} ({val!r})") from exc


def _resolve_sg_and_block(
    *,
    head_dim: int,
    gqa_tile: int,
    s_len: int,
    num_sg: int | None,
    block_t: int | None,
    v_bits: int = 4,
) -> tuple[int, int, int]:
    """Return `(sg_q, sg_t, eff_block_t)` with strict `<= 32 KiB` TG-SRAM & `<= 1024` threads/TG safety."""
    sg_q = 1 if s_len == 1 else min(s_len, 4)
    req_sg = (4 if gqa_tile >= 3 else 8) if num_sg is None else max(1, _require_int_param(num_sg, "num_sg"))
    sg_t = min(max(1, req_sg // sg_q), max(1, _MAX_TG_SIMDGPS // sg_q))
    while (
        sg_t > 1
        and _estimate_tg_sram_bytes(
            head_dim=head_dim,
            gqa_tile=gqa_tile,
            v_bits=v_bits,
            sg_q=sg_q,
            sg_t=sg_t,
        )
        > _MAX_TG_SRAM_BYTES
    ):
        sg_t -= 1
    if head_dim == 128:
        eff_block_t = 32
    else:
        eff_block_t = (32 if gqa_tile >= 3 else 16) if block_t is None else _require_int_param(block_t, "block_t")
        if eff_block_t not in _VALID_D256_BLOCK_T:
            raise ValueError(
                f"block_t for head_dim=256 must be in {_VALID_D256_BLOCK_T}, got {eff_block_t}"
            )
    return sg_q, sg_t, eff_block_t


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


def _emit_valid_q_range_code(has_sink_hot: bool, has_ragged: bool) -> str:
    """Assign `[valid_q_start, valid_q_end)` using `params[]` directly (zero live range leak into KV loop)."""
    if not has_ragged:
        if has_sink_hot:
            return """        {
            const uint s_len_p   = params[3];
            const uint l_len_p   = params[4];
            const uint causal_p  = params[8];
            const uint n_sinks_p = params[9];
            const uint n_hot_p   = params[10];
            const uint sq_c      = active_sq ? sq : 0u;
            const uint l_tot_p   = n_sinks_p + l_len_p + n_hot_p;
            const uint valid_end = (causal_p != 0u)
                ? ((l_tot_p > s_len_p) ? (l_tot_p - s_len_p + sq_c + 1u) : min(l_tot_p, sq_c + 1u))
                : l_tot_p;
            valid_q_start = 0u;
            valid_q_end   = (valid_end > n_sinks_p) ? min(l_len_p, valid_end - n_sinks_p) : 0u;
        }"""
        return """        valid_q_start = 0u;
        valid_q_end   = params[4];
        if (params[8] != 0u) {
            const uint s_len_p = params[3];
            const uint l_len_p = params[4];
            const uint sq_c    = active_sq ? sq : 0u;
            valid_q_end = (l_len_p > s_len_p) ? (l_len_p - s_len_p + sq_c + 1u) : min(l_len_p, sq_c + 1u);
        }"""

    if has_sink_hot:
        return """        {
            const uint s_len_p     = params[3];
            const uint l_len_p     = params[4];
            const uint causal_p    = params[8];
            const uint n_sinks_p   = params[9];
            const uint n_hot_p     = params[10];
            const uint use_row_hot = params[14];
            const uint sq_c        = active_sq ? sq : 0u;
            const uint l_tot_max   = n_sinks_p + l_len_p + n_hot_p;
            const uint r_end_base  = min(REnds[b_idx], l_tot_max);
            const uint r_start     = min(RStarts[b_idx], r_end_base);
            const uint valid_end_raw = (causal_p != 0u)
                ? ((r_end_base > s_len_p) ? (r_end_base - s_len_p + sq_c + 1u) : min(r_end_base, sq_c + 1u))
                : r_end_base;
            const uint valid_end = max(r_start, valid_end_raw);
            if (use_row_hot != 0u) {
                const uint s_b            = min(n_sinks_p, r_end_base);
                const uint rem_after_sink = r_end_base - s_b;
                const uint h_b            = min(min(n_hot_p, RHotLens[b_idx]), rem_after_sink);
                const uint q_len_b        = min(l_len_p, rem_after_sink - h_b);
                valid_q_start = (r_start > s_b) ? min(q_len_b, r_start - s_b) : 0u;
                valid_q_end   = (valid_end > s_b) ? min(q_len_b, valid_end - s_b) : 0u;
            } else {
                valid_q_start = (r_start > n_sinks_p) ? min(l_len_p, r_start - n_sinks_p) : 0u;
                valid_q_end   = (valid_end > n_sinks_p) ? min(l_len_p, valid_end - n_sinks_p) : 0u;
            }
        }"""

    return """        {
            const uint s_len_p    = params[3];
            const uint l_len_p    = params[4];
            const uint causal_p   = params[8];
            const uint sq_c       = active_sq ? sq : 0u;
            const uint r_end_base = min(REnds[b_idx], l_len_p);
            const uint r_start    = min(RStarts[b_idx], r_end_base);
            const uint valid_end_raw = (causal_p != 0u)
                ? ((r_end_base > s_len_p) ? (r_end_base - s_len_p + sq_c + 1u) : min(r_end_base, sq_c + 1u))
                : r_end_base;
            valid_q_start = r_start;
            valid_q_end   = max(r_start, valid_end_raw);
        }"""


def _emit_sink_hot_range_code(has_ragged: bool) -> str:
    """Emit `[sink_start, sink_end)` & `[hot_start, hot_end)` locally inside `split_id == 0u`."""
    if not has_ragged:
        return """        const uint s_len_p   = params[3];
        const uint l_len_p   = params[4];
        const uint causal_p  = params[8];
        const uint n_sinks_p = params[9];
        const uint n_hot_p   = params[10];
        const uint l_tot_p   = n_sinks_p + l_len_p + n_hot_p;
        const uint valid_end = (causal_p != 0u)
            ? ((l_tot_p > s_len_p) ? (l_tot_p - s_len_p + sq + 1u) : min(l_tot_p, sq + 1u))
            : l_tot_p;
        const uint sink_start = 0u;
        const uint sink_end   = min(n_sinks_p, valid_end);
        const uint hot_start  = 0u;
        const uint hot_end    = (valid_end > n_sinks_p + l_len_p) ? min(n_hot_p, valid_end - n_sinks_p - l_len_p) : 0u;"""

    return """        const uint s_len_p     = params[3];
        const uint l_len_p     = params[4];
        const uint causal_p    = params[8];
        const uint n_sinks_p   = params[9];
        const uint n_hot_p     = params[10];
        const uint use_row_hot = params[14];
        const uint l_tot_max   = n_sinks_p + l_len_p + n_hot_p;
        const uint r_end_base  = min(REnds[b_idx], l_tot_max);
        const uint r_start     = min(RStarts[b_idx], r_end_base);
        const uint valid_end_raw = (causal_p != 0u)
            ? ((r_end_base > s_len_p) ? (r_end_base - s_len_p + sq + 1u) : min(r_end_base, sq + 1u))
            : r_end_base;
        const uint valid_end = max(r_start, valid_end_raw);
        uint sink_start = 0u;
        uint sink_end   = 0u;
        uint hot_start  = 0u;
        uint hot_end    = 0u;
        if (use_row_hot != 0u) {
            const uint s_b            = min(n_sinks_p, r_end_base);
            const uint rem_after_sink = r_end_base - s_b;
            const uint h_b            = min(min(n_hot_p, RHotLens[b_idx]), rem_after_sink);
            const uint q_len_b        = min(l_len_p, rem_after_sink - h_b);
            const uint hot_off        = s_b + q_len_b;
            sink_start = min(s_b, r_start);
            sink_end   = min(s_b, valid_end);
            hot_start  = (r_start > hot_off) ? min(h_b, r_start - hot_off) : 0u;
            hot_end    = (valid_end > hot_off) ? min(h_b, valid_end - hot_off) : 0u;
        } else {
            const uint hot_off = n_sinks_p + l_len_p;
            sink_start = min(n_sinks_p, r_start);
            sink_end   = min(n_sinks_p, valid_end);
            hot_start  = (r_start > hot_off) ? min(n_hot_p, r_start - hot_off) : 0u;
            hot_end    = (valid_end > hot_off) ? min(n_hot_p, valid_end - hot_off) : 0u;
        }"""


def _emit_reduce_and_store_reg(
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
    """Scalarized TG reduction & store for register-resident `(m_g, l_g, o0_g, o1_g)` (`gt in {1, 2}`)."""
    num_sg = sg_q * sg_t
    d_u = f"{head_dim}u"
    guard_cond = f"active_sq{writer_guard_extra}"

    if sg_t == 1:
        st_l = [f"    if ({guard_cond}) {{"]
        st_l.append("        const uint h_q_e = params[1]; const uint s_len_e = params[3]; const uint n_sp_e = params[5]; (void)n_sp_e;")
        for g in range(gqa_tile):
            if direct_out:
                st_l.append(f"        const size_t slot_{g} = (size_t(b_idx) * h_q_e + (q_h0 + {g}u)) * s_len_e + sq;")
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
                    f"        const size_t slot_{g} = ((size_t(b_idx) * h_q_e + (q_h0 + {g}u)) * s_len_e + sq) * n_sp_e + split_id;"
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
        r_l.append(f"    {{ // TG reduce g={g} (scalarized weights, zero C-array stack)")
        r_l.append(f"        const uint sg_slot = sg_q * {sg_t}u + sg_t;")
        if writer_guard_extra:
            r_l.append(f"        if ({writer_guard_extra.removeprefix(' && ')}) {{")
            r_l.append(f"            if ({lane_zero_expr}) {{ sh_m[sg_slot] = m_{g}; sh_l[sg_slot] = l_{g}; }}")
            r_l.append(f"            const uint dst_b = sg_slot * {d_u} + d0;")
            r_l.append(f"            sh_o[dst_b+0u]=o0_{g}.x; sh_o[dst_b+1u]=o0_{g}.y; sh_o[dst_b+2u]=o0_{g}.z; sh_o[dst_b+3u]=o0_{g}.w;")
            r_l.append(f"            sh_o[dst_b+4u]=o1_{g}.x; sh_o[dst_b+5u]=o1_{g}.y; sh_o[dst_b+6u]=o1_{g}.z; sh_o[dst_b+7u]=o1_{g}.w;")
            r_l.append("        }")
        else:
            r_l.append(f"        if ({lane_zero_expr}) {{ sh_m[sg_slot] = m_{g}; sh_l[sg_slot] = l_{g}; }}")
            r_l.append(f"        const uint dst_b = sg_slot * {d_u} + d0;")
            r_l.append(f"        sh_o[dst_b+0u]=o0_{g}.x; sh_o[dst_b+1u]=o0_{g}.y; sh_o[dst_b+2u]=o0_{g}.z; sh_o[dst_b+3u]=o0_{g}.w;")
            r_l.append(f"        sh_o[dst_b+4u]=o1_{g}.x; sh_o[dst_b+5u]=o1_{g}.y; sh_o[dst_b+6u]=o1_{g}.z; sh_o[dst_b+7u]=o1_{g}.w;")
        r_l.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
        r_l.append(f"        if (sg_t == 0u && {guard_cond}) {{")
        r_l.append(f"            const uint q_off = sg_q * {sg_t}u;")
        r_l.append("            float m_all = -INFINITY;")
        for s in range(sg_t):
            r_l.append(f"            if (sh_l[q_off + {s}u] > 0.0f) m_all = metal::max(m_all, sh_m[q_off + {s}u]);")
        r_l.append("            float l_all = 0.0f;")
        for s in range(sg_t):
            r_l.append(f"            const float ls_{s} = sh_l[q_off + {s}u];")
            r_l.append(f"            const float w_{s} = (ls_{s} > 0.0f) ? metal::exp2(sh_m[q_off + {s}u] - m_all) : 0.0f;")
            r_l.append(f"            l_all += ls_{s} * w_{s};")
        if direct_out:
            r_l.append(f"            const size_t out_slot = (size_t(b_idx) * params[1] + (q_h0 + {g}u)) * params[3] + sq;")
            r_l.append("            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;")
            if return_lse:
                r_l.append(
                    f"            if ({lane_zero_expr}) {{ lse[out_slot] = (l_all > 0.0f) ? (m_all + metal::log2(l_all)) : -1e38f; }}"
                )
        else:
            r_l.append(
                f"            const size_t out_slot = ((size_t(b_idx) * params[1] + (q_h0 + {g}u)) * params[3] + sq) * params[5] + split_id;"
            )
            r_l.append(
                f"            if ({lane_zero_expr}) {{ m_out[out_slot] = (l_all > 0.0f) ? m_all : -1e38f; l_out[out_slot] = l_all; }}"
            )
        r_l.append(f"            const size_t ob = out_slot * {d_u} + d0;")
        r_l.append("            for (uint i = 0u; i < 8u; ++i) {")
        r_l.append("                float acc = 0.0f;")
        for s in range(sg_t):
            r_l.append(f"                acc = metal::fma(sh_o[(q_off + {s}u) * {d_u} + d0 + i], w_{s}, acc);")
        r_l.append("                out[ob + i] = T(acc * inv_l);" if direct_out else "                o_out[ob + i] = acc;")
        r_l.append("            }")
        r_l.append("        }")
        if g + 1 < gqa_tile:
            r_l.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
        r_l.append("    }")
    return "\n".join(r_l)


def _emit_reduce_and_store_sh_o(
    *,
    head_dim: int,
    gqa_tile: int,
    n_reg_o: int,
    sg_q: int,
    sg_t: int,
    direct_out: bool,
    return_lse: bool,
    q_lane_var: str,
    o_stride_lanes: int,
    o_head_floats: int,
    lane_zero_expr: str,
    writer_guard_extra: str,
    tfold_ml_in_regs: bool = False,
) -> str:
    """Scalarized aliased TG epilogue for `sh_o_acc` (+ optional `n_reg_o` register heads, zero extra `sh_o`)."""
    n_sh_o = gqa_tile - n_reg_o
    ml_stride = gqa_tile * 2
    d_u = f"{head_dim}u"
    guard_cond = f"active_sq{writer_guard_extra}"
    r_l: list[str] = []

    if sg_t == 1:
        if not tfold_ml_in_regs:
            r_l.append("    simdgroup_barrier(mem_flags::mem_threadgroup);")
        r_l.append(f"    if ({guard_cond}) {{")
        for g in range(gqa_tile):
            if tfold_ml_in_regs:
                r_l.append(
                    f"        {{ const float mg = quad_broadcast(m_cur, {g}u); const float lg = quad_broadcast(l_cur, {g}u);"
                )
            else:
                r_l.append(
                    f"        {{ const float mg = sh_ml[sg_slot * {ml_stride}u + {g * 2}u]; "
                    f"const float lg = sh_ml[sg_slot * {ml_stride}u + {g * 2 + 1}u];"
                )
            if direct_out:
                r_l.append(f"          const size_t slot = (size_t(b_idx) * params[1] + (q_h0 + {g}u)) * params[3] + sq;")
                r_l.append("          const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;")
                if return_lse:
                    r_l.append(
                        f"          if ({lane_zero_expr}) {{ lse[slot] = (lg > 0.0f) ? (mg + metal::log2(lg)) : -1e38f; }}"
                    )
            else:
                r_l.append(
                    f"          const size_t slot = ((size_t(b_idx) * params[1] + (q_h0 + {g}u)) * params[3] + sq) * params[5] + split_id;"
                )
                r_l.append(f"          if ({lane_zero_expr}) {{ m_out[slot] = mg; l_out[slot] = lg; }}")
            r_l.append(f"          const size_t ob = slot * {d_u} + d0;")
            if g < n_reg_o:
                if direct_out:
                    r_l.append(
                        f"          out[ob+0u]=T(o0_{g}.x*inv_l); out[ob+1u]=T(o0_{g}.y*inv_l); "
                        f"out[ob+2u]=T(o0_{g}.z*inv_l); out[ob+3u]=T(o0_{g}.w*inv_l);"
                    )
                    r_l.append(
                        f"          out[ob+4u]=T(o1_{g}.x*inv_l); out[ob+5u]=T(o1_{g}.y*inv_l); "
                        f"out[ob+6u]=T(o1_{g}.z*inv_l); out[ob+7u]=T(o1_{g}.w*inv_l);"
                    )
                else:
                    r_l.append(
                        f"          o_out[ob+0u]=o0_{g}.x; o_out[ob+1u]=o0_{g}.y; "
                        f"o_out[ob+2u]=o0_{g}.z; o_out[ob+3u]=o0_{g}.w;"
                    )
                    r_l.append(
                        f"          o_out[ob+4u]=o1_{g}.x; o_out[ob+5u]=o1_{g}.y; "
                        f"o_out[ob+6u]=o1_{g}.z; o_out[ob+7u]=o1_{g}.w;"
                    )
            else:
                sh_g = g - n_reg_o
                r_l.append(
                    f"          const uint ob0 = (sg_slot * {n_sh_o}u + {sh_g}u) * {o_head_floats}u + {q_lane_var};"
                )
                if direct_out:
                    r_l.append(
                        f"          for (uint k = 0u; k < 8u; ++k) out[ob + k] = T(sh_o_acc[ob0 + k * {o_stride_lanes}u] * inv_l);"
                    )
                else:
                    r_l.append(
                        f"          for (uint k = 0u; k < 8u; ++k) o_out[ob + k] = sh_o_acc[ob0 + k * {o_stride_lanes}u];"
                    )
            r_l.append("        }")
        r_l.append("    }")
        return "\n".join(r_l)

    if tfold_ml_in_regs:
        r_l.append("    if (lane < 4u) {")
        r_l.append("        sh_ml[sg_slot * 8u + lane * 2u + 0u] = m_cur;")
        r_l.append("        sh_ml[sg_slot * 8u + lane * 2u + 1u] = l_cur;")
        r_l.append("    }")
    r_l.append("    threadgroup_barrier(mem_flags::mem_threadgroup);")

    def _emit_sg0_reduce_head(g_expr: str, o_idx_fn: Any, ind: str) -> list[str]:
        out_l = [
            f"{ind}float m_all = -INFINITY;",
        ]
        for s in range(sg_t):
            out_l.append(
                f"{ind}if (sh_ml[(q_off + {s}u) * {ml_stride}u + ({g_expr}) * 2u + 1u] > 0.0f) "
                f"m_all = metal::max(m_all, sh_ml[(q_off + {s}u) * {ml_stride}u + ({g_expr}) * 2u]);"
            )
        out_l.append(f"{ind}float l_all = 0.0f;")
        for s in range(sg_t):
            out_l.append(f"{ind}const float ls_{s} = sh_ml[(q_off + {s}u) * {ml_stride}u + ({g_expr}) * 2u + 1u];")
            out_l.append(
                f"{ind}const float w_{s} = (ls_{s} > 0.0f) ? "
                f"metal::exp2(sh_ml[(q_off + {s}u) * {ml_stride}u + ({g_expr}) * 2u] - m_all) : 0.0f;"
            )
            out_l.append(f"{ind}l_all += ls_{s} * w_{s};")
        if direct_out:
            out_l.append(f"{ind}const size_t out_slot = (size_t(b_idx) * params[1] + (q_h0 + ({g_expr}))) * params[3] + sq;")
            out_l.append(f"{ind}const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;")
            if return_lse:
                out_l.append(
                    f"{ind}if ({lane_zero_expr}) {{ lse[out_slot] = (l_all > 0.0f) ? (m_all + metal::log2(l_all)) : -1e38f; }}"
                )
        else:
            out_l.append(
                f"{ind}const size_t out_slot = ((size_t(b_idx) * params[1] + (q_h0 + ({g_expr}))) * params[3] + sq) * params[5] + split_id;"
            )
            out_l.append(
                f"{ind}if ({lane_zero_expr}) {{ m_out[out_slot] = (l_all > 0.0f) ? m_all : -1e38f; l_out[out_slot] = l_all; }}"
            )
        out_l.append(f"{ind}const size_t ob = out_slot * {d_u} + d0;")
        out_l.append(f"{ind}for (uint i = 0u; i < 8u; ++i) {{")
        out_l.append(f"{ind}    float acc = 0.0f;")
        for s in range(sg_t):
            out_l.append(f"{ind}    acc = metal::fma(sh_o_acc[{o_idx_fn(s)}], w_{s}, acc);")
        out_l.append(f"{ind}    out[ob + i] = T(acc * inv_l);" if direct_out else f"{ind}    o_out[ob + i] = acc;")
        out_l.append(f"{ind}}}")
        return out_l

    if n_reg_o == 0:
        r_l.append(f"    if (sg_t == 0u && {guard_cond}) {{")
        r_l.append(f"        const uint q_off = sg_q * {sg_t}u;")
        r_l.append(f"        for (uint g = 0u; g < {gqa_tile}u; ++g) {{")
        r_l.extend(
            _emit_sg0_reduce_head(
                "g",
                lambda s: f"((q_off + {s}u) * {n_sh_o}u + g) * {o_head_floats}u + {q_lane_var} + i * {o_stride_lanes}u",
                "            ",
            )
        )
        r_l.append("        }")
        r_l.append("    }")
        return "\n".join(r_l)

    # First reduce all sh_o_acc-resident heads g = n_reg_o .. gqa_tile - 1
    r_l.append(f"    if (sg_t == 0u && {guard_cond}) {{")
    r_l.append(f"        const uint q_off = sg_q * {sg_t}u;")
    r_l.append(f"        for (uint sh_g = 0u; sh_g < {n_sh_o}u; ++sh_g) {{")
    r_l.append(f"            const uint g = {n_reg_o}u + sh_g;")
    r_l.extend(
        _emit_sg0_reduce_head(
            "g",
            lambda s: f"((q_off + {s}u) * {n_sh_o}u + sh_g) * {o_head_floats}u + {q_lane_var} + i * {o_stride_lanes}u",
            "            ",
        )
    )
    r_l.append("        }")
    r_l.append("    }")
    r_l.append("    threadgroup_barrier(mem_flags::mem_threadgroup);")

    # Then alias sh_o_acc[sg_slot * o_head_floats] to reduce each register-resident head g = 0 .. n_reg_o - 1
    for g in range(n_reg_o):
        r_l.append(f"    {{ // Aliased TG reduce for reg head g={g}")
        if writer_guard_extra:
            r_l.append(f"        if ({writer_guard_extra.removeprefix(' && ')}) {{")
            r_l.append(f"            const uint ob_l = sg_slot * {o_head_floats}u + {q_lane_var};")
            r_l.append(
                f"            sh_o_acc[ob_l+0u*{o_stride_lanes}u]=o0_{g}.x; sh_o_acc[ob_l+1u*{o_stride_lanes}u]=o0_{g}.y; "
                f"sh_o_acc[ob_l+2u*{o_stride_lanes}u]=o0_{g}.z; sh_o_acc[ob_l+3u*{o_stride_lanes}u]=o0_{g}.w;"
            )
            r_l.append(
                f"            sh_o_acc[ob_l+4u*{o_stride_lanes}u]=o1_{g}.x; sh_o_acc[ob_l+5u*{o_stride_lanes}u]=o1_{g}.y; "
                f"sh_o_acc[ob_l+6u*{o_stride_lanes}u]=o1_{g}.z; sh_o_acc[ob_l+7u*{o_stride_lanes}u]=o1_{g}.w;"
            )
            r_l.append("        }")
        else:
            r_l.append(f"        const uint ob_l = sg_slot * {o_head_floats}u + {q_lane_var};")
            r_l.append(
                f"        sh_o_acc[ob_l+0u*{o_stride_lanes}u]=o0_{g}.x; sh_o_acc[ob_l+1u*{o_stride_lanes}u]=o0_{g}.y; "
                f"sh_o_acc[ob_l+2u*{o_stride_lanes}u]=o0_{g}.z; sh_o_acc[ob_l+3u*{o_stride_lanes}u]=o0_{g}.w;"
            )
            r_l.append(
                f"        sh_o_acc[ob_l+4u*{o_stride_lanes}u]=o1_{g}.x; sh_o_acc[ob_l+5u*{o_stride_lanes}u]=o1_{g}.y; "
                f"sh_o_acc[ob_l+6u*{o_stride_lanes}u]=o1_{g}.z; sh_o_acc[ob_l+7u*{o_stride_lanes}u]=o1_{g}.w;"
            )
        r_l.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
        r_l.append(f"        if (sg_t == 0u && {guard_cond}) {{")
        r_l.append(f"            const uint q_off = sg_q * {sg_t}u;")
        r_l.extend(
            _emit_sg0_reduce_head(
                f"{g}u",
                lambda s: f"(q_off + {s}u) * {o_head_floats}u + {q_lane_var} + i * {o_stride_lanes}u",
                "            ",
            )
        )
        r_l.append("        }")
        if g + 1 < n_reg_o:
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
    """Zero-spill Single-pass Split-K GQA-sharing `D=256` FlashDecoding kernel (`fs-700o`)."""
    head_dim = 256
    num_sg = sg_q * sg_t
    bt_mask = block_t - 1
    use_sh_q = gqa_tile >= 2
    n_reg_o = (
        gqa_tile
        if (gqa_tile <= 2 and not (gqa_tile == 2 and v_bits == 3))
        else (0 if (gqa_tile == 4 and sg_q > 1) else 1)
    )
    n_sh_o = gqa_tile - n_reg_o
    ml_stride = gqa_tile * 2

    k_center, k_smult = _center_and_scale_mult(k_bits)
    v_center, v_smult = _center_and_scale_mult(v_bits)
    k_setup = _unpack_setup_code(head_dim, k_bits, "k")
    v_setup = _unpack_setup_code(head_dim, v_bits, "v")

    tg_decls: list[str] = []
    if use_sh_q:
        tg_decls.append(f"    threadgroup half2 sh_q[{sg_q * gqa_tile * 128}];")
        tg_decls.append(f"    threadgroup float sh_qsum[{sg_q * gqa_tile * 32}];")
    if n_sh_o > 0:
        tg_decls.append(f"    threadgroup float sh_o_acc[{num_sg * n_sh_o * 256}];")
        tg_decls.append(f"    threadgroup float sh_ml[{num_sg * ml_stride}];")
        tg_decls.append(f"    threadgroup float sh_ab[{num_sg * ml_stride}];")

    def _sh_q_expr(g: int) -> tuple[str, str, str]:
        b = f"(sg_q * {gqa_tile}u + {g}u) * 128u + lane"
        return (
            f"half4(sh_q[{b} + 0u], sh_q[{b} + 32u])",
            f"half4(sh_q[{b} + 64u], sh_q[{b} + 96u])",
            f"sh_qsum[(sg_q * {gqa_tile}u + {g}u) * 32u + lane]",
        )

    q_reg_decls = ""
    if use_sh_q:
        q_barrier = "    threadgroup_barrier(mem_flags::mem_threadgroup);" if sg_t > 1 else ""
        q_load_block = f"""    if (sg_t == 0u) {{
        for (uint g = 0u; g < {gqa_tile}u; ++g) {{
            float4 qf0 = float4(0.0f), qf1 = float4(0.0f);
            if (active_sq) {{
                const size_t qb = ((size_t(b_idx) * params[1] + (q_h0 + g)) * params[3] + sq) * 256u + d0;
                qf0 = float4(float(Q[qb+0u]), float(Q[qb+1u]), float(Q[qb+2u]), float(Q[qb+3u]));
                qf1 = float4(float(Q[qb+4u]), float(Q[qb+5u]), float(Q[qb+6u]), float(Q[qb+7u]));
            }}
            const uint qb_s = (sg_q * {gqa_tile}u + g) * 128u + lane;
            sh_q[qb_s + 0u]  = half2(half(qf0.x), half(qf0.y));
            sh_q[qb_s + 32u] = half2(half(qf0.z), half(qf0.w));
            sh_q[qb_s + 64u] = half2(half(qf1.x), half(qf1.y));
            sh_q[qb_s + 96u] = half2(half(qf1.z), half(qf1.w));
            sh_qsum[(sg_q * {gqa_tile}u + g) * 32u + lane] =
                ((qf0.x + qf0.y) + (qf0.z + qf0.w)) + ((qf1.x + qf1.y) + (qf1.z + qf1.w));
        }}
    }}
{q_barrier}"""
    else:
        q_reg_l: list[str] = []
        q_decl_l: list[str] = ["        if (active_sq) {"]
        for g in range(gqa_tile):
            q_reg_l.append(f"    half4 q0_{g} = half4(0.0h), q1_{g} = half4(0.0h); float qsum_{g} = 0.0f;")
            q_decl_l.append(f"            const size_t qb_{g} = ((size_t(b_idx) * params[1] + (q_h0 + {g}u)) * params[3] + sq) * 256u + d0;")
            q_decl_l.append(
                f"            float4 qf0_{g} = float4(float(Q[qb_{g}+0u]), float(Q[qb_{g}+1u]), float(Q[qb_{g}+2u]), float(Q[qb_{g}+3u]));"
            )
            q_decl_l.append(
                f"            float4 qf1_{g} = float4(float(Q[qb_{g}+4u]), float(Q[qb_{g}+5u]), float(Q[qb_{g}+6u]), float(Q[qb_{g}+7u]));"
            )
            q_decl_l.append(f"            q0_{g} = half4(qf0_{g}); q1_{g} = half4(qf1_{g});")
            q_decl_l.append(
                f"            qsum_{g} = ((qf0_{g}.x + qf0_{g}.y) + (qf0_{g}.z + qf0_{g}.w)) + ((qf1_{g}.x + qf1_{g}.y) + (qf1_{g}.z + qf1_{g}.w));"
            )
        q_decl_l.append("        }")
        q_reg_decls = "\n".join(q_reg_l)
        q_load_block = "\n".join(q_decl_l)

    state_l: list[str] = []
    if n_sh_o > 0:
        state_l.append(f"    const uint sg_slot = sg_q * {sg_t}u + sg_t;")
        state_l.append(
            f"    if (lane == 0u) {{\n"
            f"        for (uint g = 0u; g < {gqa_tile}u; ++g) {{\n"
            f"            sh_ml[sg_slot * {ml_stride}u + g * 2u + 0u] = -1e38f;\n"
            f"            sh_ml[sg_slot * {ml_stride}u + g * 2u + 1u] = 0.0f;\n"
            f"        }}\n"
            f"    }}"
        )
        for g in range(n_reg_o):
            state_l.append(f"    float4 o0_{g} = float4(0.0f); float4 o1_{g} = float4(0.0f);")
        state_l.append(
            f"    for (uint g = 0u; g < {n_sh_o}u; ++g) {{\n"
            f"        const uint ob_l = (sg_slot * {n_sh_o}u + g) * 256u + lane;\n"
            f"        for (uint k = 0u; k < 8u; ++k) sh_o_acc[ob_l + k * 32u] = 0.0f;\n"
            f"    }}"
        )
    else:
        for g in range(gqa_tile):
            state_l.append(f"    float m_{g} = -1e38f; float l_{g} = 0.0f;")
            state_l.append(f"    float4 o0_{g} = float4(0.0f); float4 o1_{g} = float4(0.0f);")
    state_decls = "\n".join(state_l)

    def _emit_k_phase(is_partial: bool, indent: str) -> str:
        ls = [f"{indent}{{", f"{indent}    {k_setup}"]
        if use_sh_q:
            for g in range(gqa_tile):
                q0e, q1e, qse = _sh_q_expr(g)
                ls.append(f"{indent}    const half4 q0_{g} = {q0e}; const half4 q1_{g} = {q1e};")
                ls.append(f"{indent}    const float qsum_{g} = {qse};")
        ls.append(f"{indent}    const float ks_mult_sc = {k_smult:.1f}f * scale_log2e;")
        kw_init_extra = "" if k_bits == 3 else " + k_w_lane"
        k_unroll = "#pragma unroll\n" + indent + "    " if (not is_partial and block_t <= 8) else ""
        if not is_partial:
            ls.append(f"{indent}    size_t ks_off = {_S_KS_B} + size_t(tok0) * {_S_KS_T} + grp;")
            ls.append(f"{indent}    size_t kb_off = {_S_KB_B} + size_t(tok0) * {_S_KB_T} + grp;")
            ls.append(f"{indent}    size_t kw_off = {_S_KW_B} + size_t(tok0) * {_S_KW_T}{kw_init_extra};")
            ls.append(f"{indent}    {k_unroll}for (uint r = 0u; r < {block_t}u; ++r) {{")
            ls.append(f"{indent}        const float ks_raw = float(Ks[ks_off]);")
            ls.append(f"{indent}        const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[kb_off])) * scale_log2e;")
            ls.append(f"{indent}        const float ks_eff = ks_raw * ks_mult_sc;")
            ls.append(
                _unpack_load_half4_off(
                    head_dim, k_bits, arr_w="Kw", off_var="kw_off", prefix="k", out_var="kh", indent=indent + "        "
                )
            )
            ls.append(f"{indent}        ks_off += {_S_KS_T}; kb_off += {_S_KB_T}; kw_off += {_S_KW_T};")
        else:
            ls.append(f"{indent}    for (uint r = 0u; r < valid_n; ++r) {{")
            ls.append(f"{indent}        const uint tok = tok0 + r;")
            ls.append(f"{indent}        const float ks_raw = float(Ks[{_S_KS_B} + size_t(tok) * {_S_KS_T} + grp]);")
            ls.append(
                f"{indent}        const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[{_S_KB_B} + size_t(tok) * {_S_KB_T} + grp])) * scale_log2e;"
            )
            ls.append(f"{indent}        const float ks_eff = ks_raw * ks_mult_sc;")
            ls.append(
                _unpack_load_half4(
                    head_dim,
                    k_bits,
                    arr_w="Kw",
                    h_base=_S_KW_B,
                    t_expr="tok",
                    t_stride=_S_KW_T,
                    prefix="k",
                    out_var="kh",
                    indent=indent + "        ",
                )
            )
        for g in range(gqa_tile):
            ls.append(f"{indent}        {{ const half4 dp = metal::fma(q1_{g}, kh1, q0_{g} * kh0);")
            ls.append(f"{indent}          const float kd = (float(dp.x) + float(dp.y)) + (float(dp.z) + float(dp.w));")
            ls.append(f"{indent}          const float psum = metal::fma(kd, ks_eff, kb_c * qsum_{g});")
            ls.append(f"{indent}          const float sc = simd_sum(psum);")
            ls.append(f"{indent}          if (lane_bt == r) s_lane_{g} = sc; }}")
        ls.append(f"{indent}    }}")
        ls.append(f"{indent}}}")
        return "\n".join(ls)

    def _emit_v_phase(is_partial: bool, indent: str) -> str:
        ls: list[str] = []
        if n_sh_o > 0:
            for g in range(gqa_tile):
                ls.append(f"{indent}float p_loc_{g};")
                ls.append(f"{indent}{{")
                ls.append(f"{indent}    float mb = s_lane_{g};")
                ls.append(_emit_butterfly_max("mb", block_t, indent + "    "))
                # Single-lane (lane == 0u) TG reads/writes + simd_broadcast eliminate intra-simdgroup WAR races (`fs-700o`).
                ls.append(
                    f"{indent}    const float m_old = simd_broadcast((lane == 0u) ? sh_ml[sg_slot * {ml_stride}u + {g * 2}u] : 0.0f, 0u);"
                )
                ls.append(
                    f"{indent}    const float l_old = simd_broadcast((lane == 0u) ? sh_ml[sg_slot * {ml_stride}u + {g * 2 + 1}u] : 0.0f, 0u);"
                )
                ls.append(f"{indent}    const float m_new = (l_old > 0.0f) ? metal::max(m_old, mb) : mb;")
                ls.append(f"{indent}    const float beta = metal::exp2(mb - m_new);")
                ls.append(f"{indent}    float alpha = 1.0f; float l_cur = l_old;")
                ls.append(f"{indent}    if (l_old == 0.0f || mb > m_old) {{")
                ls.append(f"{indent}        alpha = (l_old > 0.0f) ? metal::exp2(m_old - m_new) : 0.0f;")
                ls.append(f"{indent}        l_cur = l_old * alpha;")
                if g < n_reg_o:
                    ls.append(f"{indent}        o0_{g} *= alpha; o1_{g} *= alpha;")
                ls.append(f"{indent}    }}")
                if is_partial:
                    ls.append(f"{indent}    p_loc_{g} = (lane_bt < valid_n) ? metal::exp2(s_lane_{g} - mb) : 0.0f;")
                else:
                    ls.append(f"{indent}    p_loc_{g} = metal::exp2(s_lane_{g} - mb);")
                ls.append(f"{indent}    float lb = p_loc_{g};")
                ls.append(_emit_butterfly_sum("lb", block_t, indent + "    "))
                ls.append(f"{indent}    l_cur = metal::fma(lb, beta, l_cur);")
                ls.append(
                    f"{indent}    if (lane == 0u) {{ sh_ml[sg_slot*{ml_stride}u+{g * 2}u] = m_new; "
                    f"sh_ml[sg_slot*{ml_stride}u+{g * 2 + 1}u] = l_cur; "
                    f"sh_ab[sg_slot*{ml_stride}u+{g * 2}u] = alpha; "
                    f"sh_ab[sg_slot*{ml_stride}u+{g * 2 + 1}u] = beta; }}"
                )
                ls.append(f"{indent}}}")
        else:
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
            ls.append(f"{indent}half4 ob0_{g} = half4(0.0h), ob1_{g} = half4(0.0h); float pb_blk_{g} = 0.0f;")

        vw_init_extra = "" if v_bits == 3 else " + v_w_lane"
        split_v8 = v_bits == 8 and gqa_tile >= 2
        ls.append(f"{indent}{{")
        ls.append(f"{indent}    {v_setup}")
        if not is_partial:
            ls.append(f"{indent}size_t vs_off = {_S_VS_B} + size_t(tok0) * {_S_VS_T} + grp;")
            ls.append(f"{indent}size_t vb_off = {_S_VB_B} + size_t(tok0) * {_S_VB_T} + grp;")
            ls.append(f"{indent}size_t vw_off = {_S_VW_B} + size_t(tok0) * {_S_VW_T}{vw_init_extra};")
            if block_t <= 8:
                ls.append(f"{indent}#pragma unroll")
            ls.append(f"{indent}for (uint r = 0u; r < {block_t}u; ++r) {{")
            ls.append(f"{indent}    const float vs_raw = float(Vs[vs_off]);")
            ls.append(f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[vb_off]));")
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            if split_v8:
                ls.append(f"{indent}    const size_t v_cur = vw_off;")
            else:
                ls.append(
                    _unpack_load_half4_off(
                        head_dim, v_bits, arr_w="Vw", off_var="vw_off", prefix="v", out_var="vh", indent=indent + "    "
                    )
                )
            ls.append(f"{indent}    vs_off += {_S_VS_T}; vb_off += {_S_VB_T}; vw_off += {_S_VW_T};")
        else:
            ls.append(f"{indent}for (uint r = 0u; r < valid_n; ++r) {{")
            ls.append(f"{indent}    const uint tok = tok0 + r;")
            ls.append(f"{indent}    const float vs_raw = float(Vs[{_S_VS_B} + size_t(tok) * {_S_VS_T} + grp]);")
            ls.append(
                f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[{_S_VB_B} + size_t(tok) * {_S_VB_T} + grp]));"
            )
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            if split_v8:
                ls.append(f"{indent}    const size_t v_cur = {_S_VW_B} + size_t(tok) * {_S_VW_T} + v_w_lane;")
            else:
                ls.append(
                    _unpack_load_half4(
                        head_dim,
                        v_bits,
                        arr_w="Vw",
                        h_base=_S_VW_B,
                        t_expr="tok",
                        t_stride=_S_VW_T,
                        prefix="v",
                        out_var="vh",
                        indent=indent + "    ",
                    )
                )

        if split_v8:
            for g in range(gqa_tile):
                ls.append(f"{indent}    const float pv_{g} = simd_broadcast(p_loc_{g}, 0u);")
                ls.append(f"{indent}    p_loc_{g} = simd_shuffle_rotate_down(p_loc_{g}, 1u);")
                ls.append(f"{indent}    pb_blk_{g} = metal::fma(pv_{g}, vb_c, pb_blk_{g});")
                ls.append(f"{indent}    const half ps_{g} = half(pv_{g} * vs_eff);")
            ls.append(
                f"{indent}    {{ const half4 vh0 = as_type<half4>(ushort4(as_type<uchar4>(Vw[v_cur])) | ushort4(0x5400u)) - half4(72.0h);"
            )
            ls.append(
                f"{indent}      "
                + " ".join(f"ob0_{g} = metal::fma(half4(ps_{g}), vh0, ob0_{g});" for g in range(gqa_tile))
                + " }"
            )
            ls.append(
                f"{indent}    {{ const half4 vh1 = as_type<half4>(ushort4(as_type<uchar4>(Vw[v_cur + 1u])) | ushort4(0x5400u)) - half4(72.0h);"
            )
            ls.append(
                f"{indent}      "
                + " ".join(f"ob1_{g} = metal::fma(half4(ps_{g}), vh1, ob1_{g});" for g in range(gqa_tile))
                + " }"
            )
        else:
            for g in range(gqa_tile):
                # Constant-lane simd_broadcast(0) + simd_shuffle_rotate_down(1) avoids dynamic shuffle (`fs-ecqs`).
                ls.append(f"{indent}    const float pv_{g} = simd_broadcast(p_loc_{g}, 0u);")
                ls.append(f"{indent}    p_loc_{g} = simd_shuffle_rotate_down(p_loc_{g}, 1u);")
                ls.append(f"{indent}    pb_blk_{g} = metal::fma(pv_{g}, vb_c, pb_blk_{g});")
                ls.append(f"{indent}    const half ps_{g} = half(pv_{g} * vs_eff);")
                ls.append(f"{indent}    ob0_{g} = metal::fma(half4(ps_{g}), vh0, ob0_{g});")
                ls.append(f"{indent}    ob1_{g} = metal::fma(half4(ps_{g}), vh1, ob1_{g});")
        ls.append(f"{indent}}}")
        ls.append(f"{indent}}}")

        if n_sh_o > 0:
            for g in range(gqa_tile):
                if g < n_reg_o:
                    ls.append(
                        f"{indent}{{ const float b_sc = simd_broadcast((lane == 0u) ? sh_ab[sg_slot * {ml_stride}u + {g * 2 + 1}u] : 0.0f, 0u);"
                    )
                    ls.append(f"{indent}  o0_{g} = metal::fma(float4(ob0_{g}) + pb_blk_{g}, b_sc, o0_{g});")
                    ls.append(f"{indent}  o1_{g} = metal::fma(float4(ob1_{g}) + pb_blk_{g}, b_sc, o1_{g}); }}")
                else:
                    sh_g = g - n_reg_o
                    ls.append(f"{indent}{{ const uint ob_l = (sg_slot * {n_sh_o}u + {sh_g}u) * 256u + lane;")
                    ls.append(
                        f"{indent}  const float a = simd_broadcast((lane == 0u) ? sh_ab[sg_slot * {ml_stride}u + {g * 2}u] : 0.0f, 0u);"
                    )
                    ls.append(
                        f"{indent}  const float b_sc = simd_broadcast((lane == 0u) ? sh_ab[sg_slot * {ml_stride}u + {g * 2 + 1}u] : 0.0f, 0u);"
                    )
                    ls.append(
                        f"{indent}  float4 t0 = metal::fma(float4(ob0_{g}) + pb_blk_{g}, b_sc, "
                        f"float4(sh_o_acc[ob_l+0u], sh_o_acc[ob_l+32u], sh_o_acc[ob_l+64u], sh_o_acc[ob_l+96u]) * a);"
                    )
                    ls.append(
                        f"{indent}  float4 t1 = metal::fma(float4(ob1_{g}) + pb_blk_{g}, b_sc, "
                        f"float4(sh_o_acc[ob_l+128u], sh_o_acc[ob_l+160u], sh_o_acc[ob_l+192u], sh_o_acc[ob_l+224u]) * a);"
                    )
                    ls.append(
                        f"{indent}  sh_o_acc[ob_l+0u]=t0.x; sh_o_acc[ob_l+32u]=t0.y; sh_o_acc[ob_l+64u]=t0.z; sh_o_acc[ob_l+96u]=t0.w;"
                    )
                    ls.append(
                        f"{indent}  sh_o_acc[ob_l+128u]=t1.x; sh_o_acc[ob_l+160u]=t1.y; sh_o_acc[ob_l+192u]=t1.z; sh_o_acc[ob_l+224u]=t1.w; }}"
                    )
        else:
            for g in range(gqa_tile):
                ls.append(f"{indent}o0_{g} = metal::fma(float4(ob0_{g}) + pb_blk_{g}, beta_{g}, o0_{g});")
                ls.append(f"{indent}o1_{g} = metal::fma(float4(ob1_{g}) + pb_blk_{g}, beta_{g}, o1_{g});")
        return "\n".join(ls)

    s_lane_decls = "\n".join(f"                float s_lane_{g} = -1e38f;" for g in range(gqa_tile))

    sink_hot_code = ""
    if has_sink_hot:
        sh_range_code = _emit_sink_hot_range_code(has_ragged)

        def _emit_bf16_loop(k_name: str, v_name: str, start_var: str, end_var: str, base_var: str) -> str:
            lines = [
                f"        for (uint tok = {start_var} + sg_t; tok < {end_var}; tok += {sg_t}u) {{",
                f"            const size_t tb = {base_var} + size_t(tok) * 256u + d0;",
                f"            const float4 kf0 = float4(float({k_name}[tb+0u]), float({k_name}[tb+1u]), float({k_name}[tb+2u]), float({k_name}[tb+3u]));",
                f"            const float4 kf1 = float4(float({k_name}[tb+4u]), float({k_name}[tb+5u]), float({k_name}[tb+6u]), float({k_name}[tb+7u]));",
                f"            const float4 vf0 = float4(float({v_name}[tb+0u]), float({v_name}[tb+1u]), float({v_name}[tb+2u]), float({v_name}[tb+3u]));",
                f"            const float4 vf1 = float4(float({v_name}[tb+4u]), float({v_name}[tb+5u]), float({v_name}[tb+6u]), float({v_name}[tb+7u]));",
            ]
            for g in range(gqa_tile):
                if use_sh_q:
                    q0e, q1e, _ = _sh_q_expr(g)
                    q0_u, q1_u = f"float4({q0e})", f"float4({q1e})"
                else:
                    q0_u, q1_u = f"float4(q0_{g})", f"float4(q1_{g})"
                lines.append(f"            {{ const float4 dp = metal::fma({q1_u}, kf1, {q0_u} * kf0);")
                lines.append("              const float sc = simd_sum((dp.x + dp.y) + (dp.z + dp.w)) * scale_log2e;")
                if n_sh_o > 0:
                    lines.append(
                        f"              const float m_old = simd_broadcast((lane == 0u) ? sh_ml[sg_slot*{ml_stride}u+{g * 2}u] : 0.0f, 0u);"
                    )
                    lines.append(
                        f"              const float l_old = simd_broadcast((lane == 0u) ? sh_ml[sg_slot*{ml_stride}u+{g * 2 + 1}u] : 0.0f, 0u);"
                    )
                    lines.append("              const float m_new = (l_old > 0.0f) ? metal::max(m_old, sc) : sc;")
                    lines.append("              const float alpha = (l_old > 0.0f) ? metal::exp2(m_old - m_new) : 0.0f;")
                    lines.append("              const float pv = metal::exp2(sc - m_new);")
                    lines.append("              const float l_new = metal::fma(l_old, alpha, pv);")
                    lines.append(
                        f"              if (lane == 0u) {{ sh_ml[sg_slot*{ml_stride}u+{g * 2}u] = m_new; "
                        f"sh_ml[sg_slot*{ml_stride}u+{g * 2 + 1}u] = l_new; }}"
                    )
                    if g < n_reg_o:
                        lines.append(f"              o0_{g} = metal::fma(o0_{g}, alpha, pv * vf0);")
                        lines.append(f"              o1_{g} = metal::fma(o1_{g}, alpha, pv * vf1); }}")
                    else:
                        sh_g = g - n_reg_o
                        lines.append(f"              const uint ob0 = (sg_slot * {n_sh_o}u + {sh_g}u) * 256u + lane;")
                        lines.append(
                            "              float4 t0 = metal::fma(float4(sh_o_acc[ob0+0u], sh_o_acc[ob0+32u], sh_o_acc[ob0+64u], sh_o_acc[ob0+96u]), alpha, pv * vf0);"
                        )
                        lines.append(
                            "              float4 t1 = metal::fma(float4(sh_o_acc[ob0+128u], sh_o_acc[ob0+160u], sh_o_acc[ob0+192u], sh_o_acc[ob0+224u]), alpha, pv * vf1);"
                        )
                        lines.append(
                            "              sh_o_acc[ob0+0u]=t0.x; sh_o_acc[ob0+32u]=t0.y; sh_o_acc[ob0+64u]=t0.z; sh_o_acc[ob0+96u]=t0.w;"
                        )
                        lines.append(
                            "              sh_o_acc[ob0+128u]=t1.x; sh_o_acc[ob0+160u]=t1.y; sh_o_acc[ob0+192u]=t1.z; sh_o_acc[ob0+224u]=t1.w; }"
                        )
                else:
                    lines.append(f"              const float m_new = (l_{g} > 0.0f) ? metal::max(m_{g}, sc) : sc;")
                    lines.append(f"              const float alpha = (l_{g} > 0.0f) ? metal::exp2(m_{g} - m_new) : 0.0f;")
                    lines.append("              const float pv = metal::exp2(sc - m_new);")
                    lines.append(f"              l_{g} = metal::fma(l_{g}, alpha, pv); m_{g} = m_new;")
                    lines.append(f"              o0_{g} = metal::fma(o0_{g}, alpha, pv * vf0);")
                    lines.append(f"              o1_{g} = metal::fma(o1_{g}, alpha, pv * vf1); }}")
            lines.append("        }")
            return "\n".join(lines)

        sink_hot_code = f"""
    if (split_id == 0u && active_sq) {{
{sh_range_code}
        const uint sink_b = (params[12] == 1u) ? 0u : b_idx;
        const uint hot_b  = (params[13] == 1u) ? 0u : b_idx;
        const size_t sink_h_base = (size_t(sink_b) * params[2] + kv_h) * size_t(n_sinks_p) * 256u;
        const size_t hot_h_base  = (size_t(hot_b) * params[2] + kv_h) * size_t(n_hot_p) * 256u;
{_emit_bf16_loop("Ksink", "Vsink", "sink_start", "sink_end", "sink_h_base")}
{_emit_bf16_loop("Khot", "Vhot", "hot_start", "hot_end", "hot_h_base")}
    }}"""

    if n_sh_o > 0:
        reduce_and_store = _emit_reduce_and_store_sh_o(
            head_dim=head_dim,
            gqa_tile=gqa_tile,
            n_reg_o=n_reg_o,
            sg_q=sg_q,
            sg_t=sg_t,
            direct_out=direct_out,
            return_lse=return_lse,
            q_lane_var="lane",
            o_stride_lanes=32,
            o_head_floats=256,
            lane_zero_expr="lane == 0u",
            writer_guard_extra="",
        )
    else:
        reduce_and_store = _emit_reduce_and_store_reg(
            head_dim=head_dim,
            gqa_tile=gqa_tile,
            sg_q=sg_q,
            sg_t=sg_t,
            direct_out=direct_out,
            return_lse=return_lse,
            lane_zero_expr="lane == 0u",
            writer_guard_extra="",
        )

    valid_q_expr = _emit_valid_q_range_code(has_sink_hot, has_ragged)
    tg_block = "\n".join(tg_decls)

    source = f"""
    const float scale_log2e = fparams[0];

    const uint lane = thread_index_in_simdgroup;
    const uint lane_bt = lane & {bt_mask}u;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_q = sg % {sg_q}u;
    const uint sg_t = sg / {sg_q}u;
{tg_block}
{q_reg_decls}
    uint kv_h, kv_b, valid_q_start = 0u, valid_q_end = 0u, b_start, b_end;
    bool active_sq;
    {{
        const uint h_q_0    = params[1];
        const uint h_kv_0   = params[2];
        const uint n_gqa_t  = params[6];
        const uint n_sq_t   = params[7];
        const uint z_id     = threadgroup_position_in_grid.z;
        const uint sq_tile  = z_id % n_sq_t;
        const uint tmp1     = z_id / n_sq_t;
        const uint gqa_tile = tmp1 % n_gqa_t;
        const uint tmp2     = tmp1 / n_gqa_t;
        kv_h = tmp2 % h_kv_0;
        const uint b_idx = tmp2 / h_kv_0;
        kv_b = (params[11] == 1u) ? 0u : b_idx;
        const uint sq = sq_tile * {sg_q}u + sg_q;
        active_sq = (sq < params[3]);
        const uint q_h0 = kv_h * (h_q_0 / h_kv_0) + gqa_tile * {gqa_tile}u;
        const uint d0 = lane * 8u;
{q_load_block}
{valid_q_expr}
        const uint valid_q_span = (valid_q_end > valid_q_start) ? (valid_q_end - valid_q_start) : 0u;
        const uint n_blocks_all = (valid_q_span + {block_t}u - 1u) / {block_t}u;
        const uint blk_chunk = (n_blocks_all + params[5] - 1u) / params[5];
        const uint split_id = threadgroup_position_in_grid.y;
        b_start = split_id * blk_chunk;
        b_end = min(b_start + blk_chunk, n_blocks_all);
    }}
    const uint grp = lane >> 3u;
{state_decls}

    if (active_sq) {{
        for (uint bi = b_start + sg_t; bi < b_end; bi += {sg_t}u) {{
            const uint tok0 = valid_q_start + bi * {block_t}u;
            if (tok0 >= valid_q_end) break;
            if (tok0 + {block_t}u <= valid_q_end) {{
{s_lane_decls}
{_emit_k_phase(False, "                ")}
{_emit_v_phase(False, "                ")}
            }} else {{
                const uint valid_n = valid_q_end - tok0;
{s_lane_decls}
{_emit_k_phase(True, "                ")}
{_emit_v_phase(True, "                ")}
            }}
        }}
    }}

    const uint split_id = threadgroup_position_in_grid.y;
    uint b_idx, sq, q_h0;
    {{
        const uint h_q_0    = params[1];
        const uint h_kv_0   = params[2];
        const uint n_gqa_t  = params[6];
        const uint n_sq_t   = params[7];
        const uint z_id     = threadgroup_position_in_grid.z;
        const uint sq_tile  = z_id % n_sq_t;
        const uint tmp1     = z_id / n_sq_t;
        const uint gqa_tile = tmp1 % n_gqa_t;
        const uint tmp2     = tmp1 / n_gqa_t;
        b_idx = tmp2 / h_kv_0;
        sq    = sq_tile * {sg_q}u + sg_q;
        q_h0  = kv_h * (h_q_0 / h_kv_0) + gqa_tile * {gqa_tile}u;
    }}
    const uint d0 = lane * 8u;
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


def _emit_d128_tfold_gt4_source(
    *,
    k_bits: int,
    v_bits: int,
    sg_q: int,
    sg_t: int,
    has_sink_hot: bool,
    has_ragged: bool,
    direct_out: bool,
    return_lse: bool,
) -> str:
    """Emit zero-spill 4-Head Transpose-Folded `D=128` (`gqa_tile == 4`) Metal source (`9.6 KiB << 16 KiB`)."""
    num_sg = sg_q * sg_t
    k_center, k_smult = _center_and_scale_mult(k_bits)
    v_center, v_smult = _center_and_scale_mult(v_bits)
    k_setup = re.sub(r"\blane\b", "sl", _unpack_setup_code(256, k_bits, "k"))
    v_setup = re.sub(r"\blane\b", "sl", _unpack_setup_code(256, v_bits, "v"))

    tg_decls = [
        f"    threadgroup half2 sh_q[{sg_q * 4 * 64}];",
        f"    threadgroup float sh_qsum[{sg_q * 4 * 16}];",
        f"    threadgroup float sh_o_acc[{num_sg * 4 * 128}];",
    ]
    if sg_t > 1:
        tg_decls.append(f"    threadgroup float sh_ml[{num_sg * 8}];")

    q_barrier = (
        "    threadgroup_barrier(mem_flags::mem_threadgroup);"
        if sg_t > 1
        else "    simdgroup_barrier(mem_flags::mem_threadgroup);"
    )
    q_load_block = f"""    if (sg_t == 0u && hw == 0u) {{
        for (uint g = 0u; g < 4u; ++g) {{
            float4 qf0 = float4(0.0f), qf1 = float4(0.0f);
            if (active_sq) {{
                const size_t qb = ((size_t(b_idx) * params[1] + (q_h0 + g)) * params[3] + sq) * 128u + d0;
                qf0 = float4(float(Q[qb+0u]), float(Q[qb+1u]), float(Q[qb+2u]), float(Q[qb+3u]));
                qf1 = float4(float(Q[qb+4u]), float(Q[qb+5u]), float(Q[qb+6u]), float(Q[qb+7u]));
            }}
            const uint qb_s = (sg_q * 4u + g) * 64u + sl;
            sh_q[qb_s + 0u]  = half2(half(qf0.x), half(qf0.y));
            sh_q[qb_s + 16u] = half2(half(qf0.z), half(qf0.w));
            sh_q[qb_s + 32u] = half2(half(qf1.x), half(qf1.y));
            sh_q[qb_s + 48u] = half2(half(qf1.z), half(qf1.w));
            sh_qsum[(sg_q * 4u + g) * 16u + sl] =
                ((qf0.x + qf0.y) + (qf0.z + qf0.w)) + ((qf1.x + qf1.y) + (qf1.z + qf1.w));
        }}
    }}
{q_barrier}"""

    def _sh_q_expr(g: int) -> tuple[str, str, str]:
        b = f"(sg_q * 4u + {g}u) * 64u + sl"
        return (
            f"half4(sh_q[{b} + 0u], sh_q[{b} + 16u])",
            f"half4(sh_q[{b} + 32u], sh_q[{b} + 48u])",
            f"sh_qsum[(sg_q * 4u + {g}u) * 16u + sl]",
        )

    def _emit_k_phase(is_partial: bool, indent: str) -> str:
        ls = [f"{indent}{{", f"{indent}    {k_setup}"]
        for g in range(4):
            q0e, q1e, qse = _sh_q_expr(g)
            ls.append(f"{indent}    const half4 q0_{g} = {q0e}; const half4 q1_{g} = {q1e};")
            ls.append(f"{indent}    const float qsum_{g} = {qse};")
        ls.append(f"{indent}    const float ks_mult_sc = {k_smult:.1f}f * scale_log2e;")
        kw_init_extra = "" if k_bits == 3 else " + k_w_lane"
        if not is_partial:
            ls.append(f"{indent}    size_t ks_off = {_S_KS_B} + size_t(tok0 + hw) * {_S_KS_T} + grp;")
            ls.append(f"{indent}    size_t kb_off = {_S_KB_B} + size_t(tok0 + hw) * {_S_KB_T} + grp;")
            ls.append(f"{indent}    size_t kw_off = {_S_KW_B} + size_t(tok0 + hw) * {_S_KW_T}{kw_init_extra};")
            ls.append(f"{indent}    for (uint r = 0u; r < 16u; ++r) {{")
            ls.append(f"{indent}        const float ks_raw = float(Ks[ks_off]);")
            ls.append(f"{indent}        const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[kb_off])) * scale_log2e;")
            ls.append(f"{indent}        const float ks_eff = ks_raw * ks_mult_sc;")
            ls.append(
                _unpack_load_half4_off(
                    256, k_bits, arr_w="Kw", off_var="kw_off", prefix="k", out_var="kh", indent=indent + "        "
                )
            )
            ls.append(f"{indent}        ks_off += ({_S_KS_T} << 1); kb_off += ({_S_KB_T} << 1); kw_off += ({_S_KW_T} << 1);")
        else:
            ls.append(f"{indent}    for (uint r = 0u; r < n_pairs; ++r) {{")
            ls.append(f"{indent}        const uint raw_tok = tok0 + (r << 1) + hw;")
            ls.append(f"{indent}        const bool t_ok = (raw_tok < valid_q_end);")
            ls.append(f"{indent}        const uint tok = t_ok ? raw_tok : tok0;")
            ls.append(f"{indent}        const float ks_raw = float(Ks[{_S_KS_B} + size_t(tok) * {_S_KS_T} + grp]);")
            ls.append(
                f"{indent}        const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[{_S_KB_B} + size_t(tok) * {_S_KB_T} + grp])) * scale_log2e;"
            )
            ls.append(f"{indent}        const float ks_eff = ks_raw * ks_mult_sc;")
            ls.append(
                _unpack_load_half4(
                    256,
                    k_bits,
                    arr_w="Kw",
                    h_base=_S_KW_B,
                    t_expr="tok",
                    t_stride=_S_KW_T,
                    prefix="k",
                    out_var="kh",
                    indent=indent + "        ",
                )
            )
        ls.append(f"{indent}        float a01;")
        ls.append(f"{indent}        {{ const half4 dp0 = metal::fma(q1_0, kh1, q0_0 * kh0);")
        ls.append(f"{indent}          const float v0 = metal::fma((float(dp0.x)+float(dp0.y))+(float(dp0.z)+float(dp0.w)), ks_eff, kb_c * qsum_0);")
        ls.append(f"{indent}          const half4 dp1 = metal::fma(q1_1, kh1, q0_1 * kh0);")
        ls.append(f"{indent}          const float v1 = metal::fma((float(dp1.x)+float(dp1.y))+(float(dp1.z)+float(dp1.w)), ks_eff, kb_c * qsum_1);")
        ls.append(f"{indent}          a01 = (odd_l ? v1 : v0) + simd_shuffle_xor(odd_l ? v0 : v1, 1); }}")
        ls.append(f"{indent}        float a23;")
        ls.append(f"{indent}        {{ const half4 dp2 = metal::fma(q1_2, kh1, q0_2 * kh0);")
        ls.append(f"{indent}          const float v2 = metal::fma((float(dp2.x)+float(dp2.y))+(float(dp2.z)+float(dp2.w)), ks_eff, kb_c * qsum_2);")
        ls.append(f"{indent}          const half4 dp3 = metal::fma(q1_3, kh1, q0_3 * kh0);")
        ls.append(f"{indent}          const float v3 = metal::fma((float(dp3.x)+float(dp3.y))+(float(dp3.z)+float(dp3.w)), ks_eff, kb_c * qsum_3);")
        ls.append(f"{indent}          a23 = (odd_l ? v3 : v2) + simd_shuffle_xor(odd_l ? v2 : v3, 1); }}")
        ls.append(f"{indent}        float acc = (qhi_l ? a23 : a01) + simd_shuffle_xor(qhi_l ? a01 : a23, 2);")
        ls.append(f"{indent}        acc += simd_shuffle_xor(acc, 4);")
        ls.append(f"{indent}        acc += simd_shuffle_xor(acc, 8);")
        q_match = "quad_id == (r >> 2) && t_ok" if is_partial else "quad_id == (r >> 2)"
        ls.append(f"{indent}        if ({q_match}) {{")
        ls.append(f"{indent}            const uint rk = r & 3u;")
        ls.append(f"{indent}            if (rk == 0u) s0 = acc;")
        ls.append(f"{indent}            else if (rk == 1u) s1 = acc;")
        ls.append(f"{indent}            else if (rk == 2u) s2 = acc;")
        ls.append(f"{indent}            else s3 = acc;")
        ls.append(f"{indent}        }}")
        ls.append(f"{indent}    }}")
        ls.append(f"{indent}}}")
        return "\n".join(ls)

    def _emit_v_phase(is_partial: bool, indent: str) -> str:
        ls = [
            f"{indent}float mb = metal::max(metal::max(s0, s1), metal::max(s2, s3));",
            f"{indent}mb = metal::max(mb, simd_shuffle_xor(mb, 4));",
            f"{indent}mb = metal::max(mb, simd_shuffle_xor(mb, 8));",
            f"{indent}mb = metal::max(mb, simd_shuffle_xor(mb, 16));",
            f"{indent}const float m_new = (l_cur > 0.0f) ? metal::max(m_cur, mb) : mb;",
            f"{indent}const float beta_cur = metal::exp2(mb - m_new);",
            f"{indent}const float alpha_cur = (l_cur > 0.0f) ? ((mb > m_cur) ? metal::exp2(m_cur - m_new) : 1.0f) : 0.0f;",
            f"{indent}m_cur = m_new;",
        ]
        if is_partial:
            for k in range(4):
                ls.append(
                    f"{indent}float p{k} = (((((quad_id << 2) + {k}u) << 1) | hw) < valid_n) ? metal::exp2(s{k} - mb) : 0.0f;"
                )
        else:
            for k in range(4):
                ls.append(f"{indent}float p{k} = metal::exp2(s{k} - mb);")
        ls.extend(
            [
                f"{indent}float lb = (p0 + p1) + (p2 + p3);",
                f"{indent}lb += simd_shuffle_xor(lb, 4);",
                f"{indent}lb += simd_shuffle_xor(lb, 8);",
                f"{indent}lb += simd_shuffle_xor(lb, 16);",
                f"{indent}l_cur = metal::fma(lb, beta_cur, l_cur * alpha_cur);",
            ]
        )
        for g in range(4):
            ls.append(f"{indent}half4 ob0_{g} = half4(0.0h), ob1_{g} = half4(0.0h); float pb_blk_{g} = 0.0f;")

        vw_init_extra = "" if v_bits == 3 else " + v_w_lane"
        ls.append(f"{indent}{{")
        ls.append(f"{indent}    {v_setup}")
        if not is_partial:
            ls.append(f"{indent}size_t vs_off = {_S_VS_B} + size_t(tok0 + hw) * {_S_VS_T} + grp;")
            ls.append(f"{indent}size_t vb_off = {_S_VB_B} + size_t(tok0 + hw) * {_S_VB_T} + grp;")
            ls.append(f"{indent}size_t vw_off = {_S_VW_B} + size_t(tok0 + hw) * {_S_VW_T}{vw_init_extra};")
            ls.append(f"{indent}for (uint r = 0u; r < 16u; ++r) {{")
            ls.append(f"{indent}    const float vs_raw = float(Vs[vs_off]);")
            ls.append(f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[vb_off]));")
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            ls.append(
                _unpack_load_half4_off(
                    256, v_bits, arr_w="Vw", off_var="vw_off", prefix="v", out_var="vh", indent=indent + "    "
                )
            )
            ls.append(f"{indent}    vs_off += ({_S_VS_T} << 1); vb_off += ({_S_VB_T} << 1); vw_off += ({_S_VW_T} << 1);")
        else:
            ls.append(f"{indent}for (uint r = 0u; r < n_pairs; ++r) {{")
            ls.append(f"{indent}    const uint raw_tok = tok0 + (r << 1) + hw;")
            ls.append(f"{indent}    const uint tok = (raw_tok < valid_q_end) ? raw_tok : tok0;")
            ls.append(f"{indent}    const float vs_raw = float(Vs[{_S_VS_B} + size_t(tok) * {_S_VS_T} + grp]);")
            ls.append(
                f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[{_S_VB_B} + size_t(tok) * {_S_VB_T} + grp]));"
            )
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            ls.append(
                _unpack_load_half4(
                    256,
                    v_bits,
                    arr_w="Vw",
                    h_base=_S_VW_B,
                    t_expr="tok",
                    t_stride=_S_VW_T,
                    prefix="v",
                    out_var="vh",
                    indent=indent + "    ",
                )
            )

        ls.append(f"{indent}    const uint rk = r & 3u;")
        ls.append(f"{indent}    const float p_sel = (rk == 0u) ? p0 : ((rk == 1u) ? p1 : ((rk == 2u) ? p2 : p3));")
        for g in range(4):
            ls.append(
                f"{indent}    const float pv_{g} = select(simd_broadcast(p_sel, {g}u), simd_broadcast(p_sel, {16 + g}u), hw != 0u);"
            )
            ls.append(f"{indent}    pb_blk_{g} = metal::fma(pv_{g}, vb_c, pb_blk_{g});")
            ls.append(f"{indent}    const half ps_{g} = half(pv_{g} * vs_eff);")
            ls.append(f"{indent}    ob0_{g} = metal::fma(half4(ps_{g}), vh0, ob0_{g});")
            ls.append(f"{indent}    ob1_{g} = metal::fma(half4(ps_{g}), vh1, ob1_{g});")
        ls.append(f"{indent}    if (rk == 3u) {{")
        ls.append(f"{indent}        p0 = simd_shuffle_rotate_down(p0, 4u); p1 = simd_shuffle_rotate_down(p1, 4u);")
        ls.append(f"{indent}        p2 = simd_shuffle_rotate_down(p2, 4u); p3 = simd_shuffle_rotate_down(p3, 4u);")
        ls.append(f"{indent}    }}")
        ls.append(f"{indent}}}")
        ls.append(f"{indent}}}")

        for g in range(4):
            ls.append(f"{indent}{{ float4 f0 = float4(ob0_{g}) + pb_blk_{g};")
            ls.append(f"{indent}  float4 f1 = float4(ob1_{g}) + pb_blk_{g};")
            ls.append(
                f"{indent}  f0 += float4(simd_shuffle_xor(f0.x, 16), simd_shuffle_xor(f0.y, 16), "
                f"simd_shuffle_xor(f0.z, 16), simd_shuffle_xor(f0.w, 16));"
            )
            ls.append(
                f"{indent}  f1 += float4(simd_shuffle_xor(f1.x, 16), simd_shuffle_xor(f1.y, 16), "
                f"simd_shuffle_xor(f1.z, 16), simd_shuffle_xor(f1.w, 16));"
            )
            ls.append(
                f"{indent}  const float a = quad_broadcast(alpha_cur, {g}u); const float b_sc = quad_broadcast(beta_cur, {g}u);"
            )
            ls.append(f"{indent}  if (hw == 0u) {{")
            ls.append(f"{indent}      const uint ob_l = (sg_slot * 4u + {g}u) * 128u + sl;")
            ls.append(
                f"{indent}      float4 t0 = metal::fma(f0, b_sc, float4(sh_o_acc[ob_l+0u], sh_o_acc[ob_l+16u], sh_o_acc[ob_l+32u], sh_o_acc[ob_l+48u]) * a);"
            )
            ls.append(
                f"{indent}      float4 t1 = metal::fma(f1, b_sc, float4(sh_o_acc[ob_l+64u], sh_o_acc[ob_l+80u], sh_o_acc[ob_l+96u], sh_o_acc[ob_l+112u]) * a);"
            )
            ls.append(
                f"{indent}      sh_o_acc[ob_l+0u]=t0.x; sh_o_acc[ob_l+16u]=t0.y; sh_o_acc[ob_l+32u]=t0.z; sh_o_acc[ob_l+48u]=t0.w;"
            )
            ls.append(
                f"{indent}      sh_o_acc[ob_l+64u]=t1.x; sh_o_acc[ob_l+80u]=t1.y; sh_o_acc[ob_l+96u]=t1.z; sh_o_acc[ob_l+112u]=t1.w;"
            )
            ls.append(f"{indent}  }} }}")
        return "\n".join(ls)

    sink_hot_code = ""
    if has_sink_hot:
        sh_range_code = _emit_sink_hot_range_code(has_ragged)

        def _emit_bf16_loop(k_name: str, v_name: str, start_var: str, end_var: str, base_var: str) -> str:
            ls = [
                f"        for (uint tok = {start_var} + sg_t; tok < {end_var}; tok += {sg_t}u) {{",
                f"            const size_t tb = {base_var} + size_t(tok) * 128u + d0;",
                f"            const float4 kf0 = float4(float({k_name}[tb+0u]), float({k_name}[tb+1u]), float({k_name}[tb+2u]), float({k_name}[tb+3u]));",
                f"            const float4 kf1 = float4(float({k_name}[tb+4u]), float({k_name}[tb+5u]), float({k_name}[tb+6u]), float({k_name}[tb+7u]));",
            ]
            for g in range(4):
                q0e, q1e, _ = _sh_q_expr(g)
                ls.append(f"            const float4 dp_{g} = metal::fma(float4({q1e}), kf1, float4({q0e}) * kf0);")
                ls.append(f"            const float v_{g} = ((dp_{g}.x + dp_{g}.y) + (dp_{g}.z + dp_{g}.w)) * scale_log2e;")
            ls.append("            float a01 = (odd_l ? v_1 : v_0) + simd_shuffle_xor(odd_l ? v_0 : v_1, 1);")
            ls.append("            float a23 = (odd_l ? v_3 : v_2) + simd_shuffle_xor(odd_l ? v_2 : v_3, 1);")
            ls.append("            float sc_cur = (qhi_l ? a23 : a01) + simd_shuffle_xor(qhi_l ? a01 : a23, 2);")
            ls.append("            sc_cur += simd_shuffle_xor(sc_cur, 4); sc_cur += simd_shuffle_xor(sc_cur, 8);")
            ls.append("            const float m_new = (l_cur > 0.0f) ? metal::max(m_cur, sc_cur) : sc_cur;")
            ls.append("            const float alpha_c = (l_cur > 0.0f) ? metal::exp2(m_cur - m_new) : 0.0f;")
            ls.append("            const float pv_c = metal::exp2(sc_cur - m_new);")
            ls.append("            l_cur = metal::fma(l_cur, alpha_c, pv_c); m_cur = m_new;")
            ls.append(
                f"            const float4 vf0 = float4(float({v_name}[tb+0u]), float({v_name}[tb+1u]), float({v_name}[tb+2u]), float({v_name}[tb+3u]));"
            )
            ls.append(
                f"            const float4 vf1 = float4(float({v_name}[tb+4u]), float({v_name}[tb+5u]), float({v_name}[tb+6u]), float({v_name}[tb+7u]));"
            )
            for g in range(4):
                ls.append(
                    f"            {{ const float a = quad_broadcast(alpha_c, {g}u); const float pv = quad_broadcast(pv_c, {g}u);"
                )
                ls.append("              if (hw == 0u) {")
                ls.append(f"                  const uint ob0 = (sg_slot * 4u + {g}u) * 128u + sl;")
                ls.append(
                    "                  float4 t0 = metal::fma(float4(sh_o_acc[ob0+0u], sh_o_acc[ob0+16u], sh_o_acc[ob0+32u], sh_o_acc[ob0+48u]), a, pv * vf0);"
                )
                ls.append(
                    "                  float4 t1 = metal::fma(float4(sh_o_acc[ob0+64u], sh_o_acc[ob0+80u], sh_o_acc[ob0+96u], sh_o_acc[ob0+112u]), a, pv * vf1);"
                )
                ls.append(
                    "                  sh_o_acc[ob0+0u]=t0.x; sh_o_acc[ob0+16u]=t0.y; sh_o_acc[ob0+32u]=t0.z; sh_o_acc[ob0+48u]=t0.w;"
                )
                ls.append(
                    "                  sh_o_acc[ob0+64u]=t1.x; sh_o_acc[ob0+80u]=t1.y; sh_o_acc[ob0+96u]=t1.z; sh_o_acc[ob0+112u]=t1.w;"
                )
                ls.append("              } }")
            ls.append("        }")
            return "\n".join(ls)

        sink_hot_code = f"""
    if (split_id == 0u && active_sq) {{
{sh_range_code}
        const uint sink_b = (params[12] == 1u) ? 0u : b_idx;
        const uint hot_b  = (params[13] == 1u) ? 0u : b_idx;
        const size_t sink_h_base = (size_t(sink_b) * params[2] + kv_h) * size_t(n_sinks_p) * 128u;
        const size_t hot_h_base  = (size_t(hot_b) * params[2] + kv_h) * size_t(n_hot_p) * 128u;
{_emit_bf16_loop("Ksink", "Vsink", "sink_start", "sink_end", "sink_h_base")}
{_emit_bf16_loop("Khot", "Vhot", "hot_start", "hot_end", "hot_h_base")}
    }}"""

    reduce_and_store = _emit_reduce_and_store_sh_o(
        head_dim=128,
        gqa_tile=4,
        n_reg_o=0,
        sg_q=sg_q,
        sg_t=sg_t,
        direct_out=direct_out,
        return_lse=return_lse,
        q_lane_var="sl",
        o_stride_lanes=16,
        o_head_floats=128,
        lane_zero_expr="sl == 0u",
        writer_guard_extra=" && hw == 0u",
        tfold_ml_in_regs=True,
    )
    valid_q_expr = _emit_valid_q_range_code(has_sink_hot, has_ragged)
    tg_block = "\n".join(tg_decls)

    return f"""
    const float scale_log2e = fparams[0];

    const uint lane = thread_index_in_simdgroup;
    const uint hw = lane >> 4;
    const uint sl = lane & 15u;
    const uint quad_id = sl >> 2;
    const bool odd_l = (sl & 1u) != 0u;
    const bool qhi_l = (sl & 2u) != 0u;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_q = sg % {sg_q}u;
    const uint sg_t = sg / {sg_q}u;
    const uint sg_slot = sg_q * {sg_t}u + sg_t;
{tg_block}
    uint kv_h, kv_b, valid_q_start = 0u, valid_q_end = 0u, b_start, b_end;
    bool active_sq;
    {{
        const uint h_q_0    = params[1];
        const uint h_kv_0   = params[2];
        const uint n_gqa_t  = params[6];
        const uint n_sq_t   = params[7];
        const uint z_id     = threadgroup_position_in_grid.z;
        const uint sq_tile  = z_id % n_sq_t;
        const uint tmp1     = z_id / n_sq_t;
        const uint gqa_tile = tmp1 % n_gqa_t;
        const uint tmp2     = tmp1 / n_gqa_t;
        kv_h = tmp2 % h_kv_0;
        const uint b_idx = tmp2 / h_kv_0;
        kv_b = (params[11] == 1u) ? 0u : b_idx;
        const uint sq = sq_tile * {sg_q}u + sg_q;
        active_sq = (sq < params[3]);
        const uint q_h0 = kv_h * (h_q_0 / h_kv_0) + gqa_tile * 4u;
        const uint d0 = sl * 8u;
{q_load_block}
{valid_q_expr}
        const uint valid_q_span = (valid_q_end > valid_q_start) ? (valid_q_end - valid_q_start) : 0u;
        const uint n_blocks_all = (valid_q_span + 31u) >> 5;
        const uint blk_chunk = (n_blocks_all + params[5] - 1u) / params[5];
        const uint split_id = threadgroup_position_in_grid.y;
        b_start = split_id * blk_chunk;
        b_end = min(b_start + blk_chunk, n_blocks_all);
    }}
    const uint grp = sl >> 3;
    float m_cur = -1e38f; float l_cur = 0.0f;
    if (hw == 0u) {{
        for (uint g = 0u; g < 4u; ++g) {{
            const uint ob_l = (sg_slot * 4u + g) * 128u + sl;
            for (uint k = 0u; k < 8u; ++k) sh_o_acc[ob_l + k * 16u] = 0.0f;
        }}
    }}

    if (active_sq) {{
        for (uint bi = b_start + sg_t; bi < b_end; bi += {sg_t}u) {{
            const uint tok0 = valid_q_start + (bi << 5);
            if (tok0 >= valid_q_end) break;
            if (tok0 + 32u <= valid_q_end) {{
                float s0 = -1e38f, s1 = -1e38f, s2 = -1e38f, s3 = -1e38f;
{_emit_k_phase(False, "                ")}
{_emit_v_phase(False, "                ")}
            }} else {{
                const uint valid_n = valid_q_end - tok0;
                const uint n_pairs = (valid_n + 1u) >> 1;
                float s0 = -1e38f, s1 = -1e38f, s2 = -1e38f, s3 = -1e38f;
{_emit_k_phase(True, "                ")}
{_emit_v_phase(True, "                ")}
            }}
        }}
    }}

    const uint split_id = threadgroup_position_in_grid.y;
    uint b_idx, sq, q_h0;
    {{
        const uint h_q_0    = params[1];
        const uint h_kv_0   = params[2];
        const uint n_gqa_t  = params[6];
        const uint n_sq_t   = params[7];
        const uint z_id     = threadgroup_position_in_grid.z;
        const uint sq_tile  = z_id % n_sq_t;
        const uint tmp1     = z_id / n_sq_t;
        const uint gqa_tile = tmp1 % n_gqa_t;
        const uint tmp2     = tmp1 / n_gqa_t;
        b_idx = tmp2 / h_kv_0;
        sq    = sq_tile * {sg_q}u + sg_q;
        q_h0  = kv_h * (h_q_0 / h_kv_0) + gqa_tile * 4u;
    }}
    const uint d0 = sl * 8u;
{sink_hot_code}
{reduce_and_store}
    """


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
    """Zero-spill 2-Token-Per-SIMD `D=128` FlashDecoding (`hw=0` even tok, `hw=1` odd tok; 16 lanes x 8 elems)."""
    in_names = ["Q", "Kw", "Ks", "Kb", "Vw", "Vs", "Vb", "params", "fparams"]
    if has_sink_hot:
        in_names.extend(["Ksink", "Vsink", "Khot", "Vhot"])
    if has_ragged:
        in_names.extend(["RStarts", "REnds", "RHotLens"])
    if direct_out:
        out_names = ["out", "lse"] if return_lse else ["out"]
    else:
        out_names = ["o_out", "m_out", "l_out"]

    if gqa_tile == 4:
        source = _emit_d128_tfold_gt4_source(
            k_bits=k_bits,
            v_bits=v_bits,
            sg_q=sg_q,
            sg_t=sg_t,
            has_sink_hot=has_sink_hot,
            has_ragged=has_ragged,
            direct_out=direct_out,
            return_lse=return_lse,
        )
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

    num_sg = sg_q * sg_t
    use_sh_q = gqa_tile >= 2
    use_sh_o_acc = gqa_tile == 3 or (gqa_tile == 2 and v_bits == 3)
    ml_stride = gqa_tile * 2
    k_center, k_smult = _center_and_scale_mult(k_bits)
    v_center, v_smult = _center_and_scale_mult(v_bits)

    def _setup_sl(bits: int, prefix: str) -> str:
        return re.sub(r"\blane\b", "sl", _unpack_setup_code(256, bits, prefix))

    k_setup = _setup_sl(k_bits, "k")
    v_setup = _setup_sl(v_bits, "v")

    tg_decls: list[str] = []
    if use_sh_q:
        tg_decls.append(f"    threadgroup half2 sh_q[{sg_q * gqa_tile * 64}];")
        tg_decls.append(f"    threadgroup float sh_qsum[{sg_q * gqa_tile * 16}];")
    if use_sh_o_acc:
        tg_decls.append(f"    threadgroup float sh_o_acc[{num_sg * gqa_tile * 128}];")
        tg_decls.append(f"    threadgroup float sh_ml[{num_sg * ml_stride}];")
        tg_decls.append(f"    threadgroup float sh_ab[{num_sg * ml_stride}];")

    def _sh_q_expr(g: int) -> tuple[str, str, str]:
        b = f"(sg_q * {gqa_tile}u + {g}u) * 64u + sl"
        return (
            f"half4(sh_q[{b} + 0u], sh_q[{b} + 16u])",
            f"half4(sh_q[{b} + 32u], sh_q[{b} + 48u])",
            f"sh_qsum[(sg_q * {gqa_tile}u + {g}u) * 16u + sl]",
        )

    q_reg_decls = ""
    if use_sh_q:
        q_barrier = (
            "    threadgroup_barrier(mem_flags::mem_threadgroup);"
            if sg_t > 1
            else "    simdgroup_barrier(mem_flags::mem_threadgroup);"
        )
        q_load_block = f"""    if (sg_t == 0u && hw == 0u) {{
        for (uint g = 0u; g < {gqa_tile}u; ++g) {{
            float4 qf0 = float4(0.0f), qf1 = float4(0.0f);
            if (active_sq) {{
                const size_t qb = ((size_t(b_idx) * params[1] + (q_h0 + g)) * params[3] + sq) * 128u + d0;
                qf0 = float4(float(Q[qb+0u]), float(Q[qb+1u]), float(Q[qb+2u]), float(Q[qb+3u]));
                qf1 = float4(float(Q[qb+4u]), float(Q[qb+5u]), float(Q[qb+6u]), float(Q[qb+7u]));
            }}
            const uint qb_s = (sg_q * {gqa_tile}u + g) * 64u + sl;
            sh_q[qb_s + 0u]  = half2(half(qf0.x), half(qf0.y));
            sh_q[qb_s + 16u] = half2(half(qf0.z), half(qf0.w));
            sh_q[qb_s + 32u] = half2(half(qf1.x), half(qf1.y));
            sh_q[qb_s + 48u] = half2(half(qf1.z), half(qf1.w));
            sh_qsum[(sg_q * {gqa_tile}u + g) * 16u + sl] =
                ((qf0.x + qf0.y) + (qf0.z + qf0.w)) + ((qf1.x + qf1.y) + (qf1.z + qf1.w));
        }}
    }}
{q_barrier}"""
    else:
        q_reg_l: list[str] = []
        q_decl_l: list[str] = ["        if (active_sq) {"]
        for g in range(gqa_tile):
            q_reg_l.append(f"    half4 q0_{g} = half4(0.0h), q1_{g} = half4(0.0h); float qsum_{g} = 0.0f;")
            q_decl_l.append(f"            const size_t qb_{g} = ((size_t(b_idx) * params[1] + (q_h0 + {g}u)) * params[3] + sq) * 128u + d0;")
            q_decl_l.append(
                f"            float4 qf0_{g} = float4(float(Q[qb_{g}+0u]), float(Q[qb_{g}+1u]), float(Q[qb_{g}+2u]), float(Q[qb_{g}+3u]));"
            )
            q_decl_l.append(
                f"            float4 qf1_{g} = float4(float(Q[qb_{g}+4u]), float(Q[qb_{g}+5u]), float(Q[qb_{g}+6u]), float(Q[qb_{g}+7u]));"
            )
            q_decl_l.append(f"            q0_{g} = half4(qf0_{g}); q1_{g} = half4(qf1_{g});")
            q_decl_l.append(
                f"            qsum_{g} = ((qf0_{g}.x + qf0_{g}.y) + (qf0_{g}.z + qf0_{g}.w)) + ((qf1_{g}.x + qf1_{g}.y) + (qf1_{g}.z + qf1_{g}.w));"
            )
        q_decl_l.append("        }")
        q_reg_decls = "\n".join(q_reg_l)
        q_load_block = "\n".join(q_decl_l)

    state_l: list[str] = []
    if use_sh_o_acc:
        state_l.append(f"    const uint sg_slot = sg_q * {sg_t}u + sg_t;")
        state_l.append(
            f"    if (lane == 0u) {{\n"
            f"        for (uint g = 0u; g < {gqa_tile}u; ++g) {{\n"
            f"            sh_ml[sg_slot * {ml_stride}u + g * 2u + 0u] = -1e38f;\n"
            f"            sh_ml[sg_slot * {ml_stride}u + g * 2u + 1u] = 0.0f;\n"
            f"        }}\n"
            f"    }}\n"
            f"    if (hw == 0u) {{\n"
            f"        for (uint g = 0u; g < {gqa_tile}u; ++g) {{\n"
            f"            const uint ob_l = (sg_slot * {gqa_tile}u + g) * 128u + sl;\n"
            f"            for (uint k = 0u; k < 8u; ++k) sh_o_acc[ob_l + k * 16u] = 0.0f;\n"
            f"        }}\n"
            f"    }}"
        )
    else:
        for g in range(gqa_tile):
            state_l.append(f"    float m_{g} = -1e38f, l_{g} = 0.0f;")
            state_l.append(f"    float4 o0_{g} = float4(0.0f), o1_{g} = float4(0.0f);")
    state_decls = "\n".join(state_l)

    def _emit_k_phase(is_partial: bool, indent: str) -> str:
        ls = [f"{indent}{{", f"{indent}    {k_setup}"]
        if use_sh_q:
            for g in range(gqa_tile):
                q0e, q1e, qse = _sh_q_expr(g)
                ls.append(f"{indent}    const half4 q0_{g} = {q0e}; const half4 q1_{g} = {q1e};")
                ls.append(f"{indent}    const float qsum_{g} = {qse};")
        ls.append(f"{indent}    const float ks_mult_sc = {k_smult:.1f}f * scale_log2e;")
        kw_init_extra = "" if k_bits == 3 else " + k_w_lane"
        if not is_partial:
            ls.append(f"{indent}    size_t ks_off = {_S_KS_B} + size_t(tok0 + hw) * {_S_KS_T} + grp;")
            ls.append(f"{indent}    size_t kb_off = {_S_KB_B} + size_t(tok0 + hw) * {_S_KB_T} + grp;")
            ls.append(f"{indent}    size_t kw_off = {_S_KW_B} + size_t(tok0 + hw) * {_S_KW_T}{kw_init_extra};")
            ls.append(f"{indent}    for (uint r = 0u; r < 16u; ++r) {{")
            ls.append(f"{indent}        const float ks_raw = float(Ks[ks_off]);")
            ls.append(f"{indent}        const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[kb_off])) * scale_log2e;")
            ls.append(f"{indent}        const float ks_eff = ks_raw * ks_mult_sc;")
            ls.append(
                _unpack_load_half4_off(
                    256, k_bits, arr_w="Kw", off_var="kw_off", prefix="k", out_var="kh", indent=indent + "        "
                )
            )
            ls.append(f"{indent}        ks_off += ({_S_KS_T} << 1); kb_off += ({_S_KB_T} << 1); kw_off += ({_S_KW_T} << 1);")
        else:
            ls.append(f"{indent}    for (uint r = 0u; r < n_pairs; ++r) {{")
            ls.append(f"{indent}        const uint raw_tok = tok0 + (r << 1) + hw;")
            ls.append(f"{indent}        const bool t_ok = (raw_tok < valid_q_end);")
            ls.append(f"{indent}        const uint tok = t_ok ? raw_tok : tok0;")
            ls.append(f"{indent}        const float ks_raw = float(Ks[{_S_KS_B} + size_t(tok) * {_S_KS_T} + grp]);")
            ls.append(
                f"{indent}        const float kb_c = metal::fma({k_center:.1f}f, ks_raw, float(Kb[{_S_KB_B} + size_t(tok) * {_S_KB_T} + grp])) * scale_log2e;"
            )
            ls.append(f"{indent}        const float ks_eff = ks_raw * ks_mult_sc;")
            ls.append(
                _unpack_load_half4(
                    256,
                    k_bits,
                    arr_w="Kw",
                    h_base=_S_KW_B,
                    t_expr="tok",
                    t_stride=_S_KW_T,
                    prefix="k",
                    out_var="kh",
                    indent=indent + "        ",
                )
            )
        cond = "(sl == r && t_ok)" if is_partial else "sl == r"
        for g in range(gqa_tile):
            ls.append(f"{indent}        {{ const half4 dp = metal::fma(q1_{g}, kh1, q0_{g} * kh0);")
            ls.append(f"{indent}          const float kd = (float(dp.x) + float(dp.y)) + (float(dp.z) + float(dp.w));")
            ls.append(f"{indent}          float sc = metal::fma(kd, ks_eff, kb_c * qsum_{g});")
            ls.append(f"{indent}          sc += simd_shuffle_xor(sc, 1); sc += simd_shuffle_xor(sc, 2);")
            ls.append(f"{indent}          sc += simd_shuffle_xor(sc, 4); sc += simd_shuffle_xor(sc, 8);")
            ls.append(f"{indent}          if ({cond}) s_lane_{g} = sc; }}")
        ls.append(f"{indent}    }}")
        ls.append(f"{indent}}}")
        return "\n".join(ls)

    def _emit_block32_v(is_partial: bool, indent: str) -> str:
        ls: list[str] = []
        if use_sh_o_acc:
            for g in range(gqa_tile):
                ls.append(f"{indent}float p_loc_{g};")
                ls.append(f"{indent}{{")
                ls.append(f"{indent}    float mb = s_lane_{g};")
                ls.append(_emit_butterfly_max("mb", 32, indent + "    "))
                # Single-lane (lane == 0u) TG reads/writes + simd_broadcast eliminate intra-simdgroup WAR races (`fs-700o`).
                ls.append(
                    f"{indent}    const float m_old = simd_broadcast((lane == 0u) ? sh_ml[sg_slot * {ml_stride}u + {g * 2}u] : 0.0f, 0u);"
                )
                ls.append(
                    f"{indent}    const float l_old = simd_broadcast((lane == 0u) ? sh_ml[sg_slot * {ml_stride}u + {g * 2 + 1}u] : 0.0f, 0u);"
                )
                ls.append(f"{indent}    const float m_new = (l_old > 0.0f) ? metal::max(m_old, mb) : mb;")
                ls.append(f"{indent}    const float beta = metal::exp2(mb - m_new);")
                ls.append(f"{indent}    float alpha = 1.0f; float l_cur = l_old;")
                ls.append(f"{indent}    if (l_old == 0.0f || mb > m_old) {{")
                ls.append(f"{indent}        alpha = (l_old > 0.0f) ? metal::exp2(m_old - m_new) : 0.0f;")
                ls.append(f"{indent}        l_cur = l_old * alpha;")
                ls.append(f"{indent}    }}")
                if is_partial:
                    ls.append(f"{indent}    p_loc_{g} = ((((sl << 1) | hw) < valid_n) ? metal::exp2(s_lane_{g} - mb) : 0.0f);")
                else:
                    ls.append(f"{indent}    p_loc_{g} = metal::exp2(s_lane_{g} - mb);")
                ls.append(f"{indent}    float lb = p_loc_{g};")
                ls.append(_emit_butterfly_sum("lb", 32, indent + "    "))
                ls.append(f"{indent}    l_cur = metal::fma(lb, beta, l_cur);")
                ls.append(
                    f"{indent}    if (lane == 0u) {{ sh_ml[sg_slot*{ml_stride}u+{g * 2}u] = m_new; "
                    f"sh_ml[sg_slot*{ml_stride}u+{g * 2 + 1}u] = l_cur; "
                    f"sh_ab[sg_slot*{ml_stride}u+{g * 2}u] = alpha; "
                    f"sh_ab[sg_slot*{ml_stride}u+{g * 2 + 1}u] = beta; }}"
                )
                ls.append(f"{indent}}}")
        else:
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

        vw_init_extra = "" if v_bits == 3 else " + v_w_lane"
        split_v8 = v_bits == 8 and gqa_tile >= 2
        ls.append(f"{indent}{{")
        ls.append(f"{indent}    {v_setup}")
        if not is_partial:
            ls.append(f"{indent}size_t vs_off = {_S_VS_B} + size_t(tok0 + hw) * {_S_VS_T} + grp;")
            ls.append(f"{indent}size_t vb_off = {_S_VB_B} + size_t(tok0 + hw) * {_S_VB_T} + grp;")
            ls.append(f"{indent}size_t vw_off = {_S_VW_B} + size_t(tok0 + hw) * {_S_VW_T}{vw_init_extra};")
            ls.append(f"{indent}for (uint r = 0u; r < 16u; ++r) {{")
            ls.append(f"{indent}    const float vs_raw = float(Vs[vs_off]);")
            ls.append(f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[vb_off]));")
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            if split_v8:
                ls.append(f"{indent}    const size_t v_cur = vw_off;")
            else:
                ls.append(
                    _unpack_load_half4_off(
                        256, v_bits, arr_w="Vw", off_var="vw_off", prefix="v", out_var="vh", indent=indent + "    "
                    )
                )
            ls.append(f"{indent}    vs_off += ({_S_VS_T} << 1); vb_off += ({_S_VB_T} << 1); vw_off += ({_S_VW_T} << 1);")
        else:
            ls.append(f"{indent}for (uint r = 0u; r < n_pairs; ++r) {{")
            ls.append(f"{indent}    const uint raw_tok = tok0 + (r << 1) + hw;")
            ls.append(f"{indent}    const uint tok = (raw_tok < valid_q_end) ? raw_tok : tok0;")
            ls.append(f"{indent}    const float vs_raw = float(Vs[{_S_VS_B} + size_t(tok) * {_S_VS_T} + grp]);")
            ls.append(
                f"{indent}    const float vb_c = metal::fma({v_center:.1f}f, vs_raw, float(Vb[{_S_VB_B} + size_t(tok) * {_S_VB_T} + grp]));"
            )
            ls.append(f"{indent}    const float vs_eff = vs_raw * {v_smult:.1f}f;")
            if split_v8:
                ls.append(f"{indent}    const size_t v_cur = {_S_VW_B} + size_t(tok) * {_S_VW_T} + v_w_lane;")
            else:
                ls.append(
                    _unpack_load_half4(
                        256,
                        v_bits,
                        arr_w="Vw",
                        h_base=_S_VW_B,
                        t_expr="tok",
                        t_stride=_S_VW_T,
                        prefix="v",
                        out_var="vh",
                        indent=indent + "    ",
                    )
                )

        if split_v8:
            for g in range(gqa_tile):
                ls.append(f"{indent}    const float pv0_{g} = simd_broadcast(p_loc_{g}, 0u);")
                ls.append(f"{indent}    const float pv1_{g} = simd_broadcast(p_loc_{g}, 16u);")
                ls.append(f"{indent}    const float pv_{g} = select(pv0_{g}, pv1_{g}, hw != 0u);")
                ls.append(f"{indent}    p_loc_{g} = simd_shuffle_rotate_down(p_loc_{g}, 1u);")
                ls.append(f"{indent}    pb_blk_{g} = metal::fma(pv_{g}, vb_c, pb_blk_{g});")
                ls.append(f"{indent}    const half ps_{g} = half(pv_{g} * vs_eff);")
            ls.append(
                f"{indent}    {{ const half4 vh0 = as_type<half4>(ushort4(as_type<uchar4>(Vw[v_cur])) | ushort4(0x5400u)) - half4(72.0h);"
            )
            ls.append(
                f"{indent}      "
                + " ".join(f"ob0_{g} = metal::fma(half4(ps_{g}), vh0, ob0_{g});" for g in range(gqa_tile))
                + " }"
            )
            ls.append(
                f"{indent}    {{ const half4 vh1 = as_type<half4>(ushort4(as_type<uchar4>(Vw[v_cur + 1u])) | ushort4(0x5400u)) - half4(72.0h);"
            )
            ls.append(
                f"{indent}      "
                + " ".join(f"ob1_{g} = metal::fma(half4(ps_{g}), vh1, ob1_{g});" for g in range(gqa_tile))
                + " }"
            )
        else:
            for g in range(gqa_tile):
                # Constant-lane broadcast + rotate_down eliminates lane-divergent SHUFFLE_RANDOM_DIFF32 (`fs-ecqs`).
                ls.append(f"{indent}    const float pv0_{g} = simd_broadcast(p_loc_{g}, 0u);")
                ls.append(f"{indent}    const float pv1_{g} = simd_broadcast(p_loc_{g}, 16u);")
                ls.append(f"{indent}    const float pv_{g} = select(pv0_{g}, pv1_{g}, hw != 0u);")
                ls.append(f"{indent}    p_loc_{g} = simd_shuffle_rotate_down(p_loc_{g}, 1u);")
                ls.append(f"{indent}    pb_blk_{g} = metal::fma(pv_{g}, vb_c, pb_blk_{g});")
                ls.append(f"{indent}    const half ps_{g} = half(pv_{g} * vs_eff);")
                ls.append(f"{indent}    ob0_{g} = metal::fma(half4(ps_{g}), vh0, ob0_{g});")
                ls.append(f"{indent}    ob1_{g} = metal::fma(half4(ps_{g}), vh1, ob1_{g});")
        ls.append(f"{indent}}}")
        ls.append(f"{indent}}}")

        if use_sh_o_acc:
            for g in range(gqa_tile):
                ls.append(f"{indent}{{ float4 f0 = float4(ob0_{g}) + pb_blk_{g};")
                ls.append(f"{indent}  float4 f1 = float4(ob1_{g}) + pb_blk_{g};")
                ls.append(
                    f"{indent}  f0 += float4(simd_shuffle_xor(f0.x, 16), simd_shuffle_xor(f0.y, 16), "
                    f"simd_shuffle_xor(f0.z, 16), simd_shuffle_xor(f0.w, 16));"
                )
                ls.append(
                    f"{indent}  f1 += float4(simd_shuffle_xor(f1.x, 16), simd_shuffle_xor(f1.y, 16), "
                    f"simd_shuffle_xor(f1.z, 16), simd_shuffle_xor(f1.w, 16));"
                )
                ls.append(
                    f"{indent}  const float a = simd_broadcast((lane == 0u) ? sh_ab[sg_slot * {ml_stride}u + {g * 2}u] : 0.0f, 0u);"
                )
                ls.append(
                    f"{indent}  const float b_sc = simd_broadcast((lane == 0u) ? sh_ab[sg_slot * {ml_stride}u + {g * 2 + 1}u] : 0.0f, 0u);"
                )
                ls.append(f"{indent}  if (hw == 0u) {{")
                ls.append(f"{indent}      const uint ob_l = (sg_slot * {gqa_tile}u + {g}u) * 128u + sl;")
                ls.append(
                    f"{indent}      float4 t0 = metal::fma(f0, b_sc, float4(sh_o_acc[ob_l+0u], sh_o_acc[ob_l+16u], sh_o_acc[ob_l+32u], sh_o_acc[ob_l+48u]) * a);"
                )
                ls.append(
                    f"{indent}      float4 t1 = metal::fma(f1, b_sc, float4(sh_o_acc[ob_l+64u], sh_o_acc[ob_l+80u], sh_o_acc[ob_l+96u], sh_o_acc[ob_l+112u]) * a);"
                )
                ls.append(
                    f"{indent}      sh_o_acc[ob_l+0u]=t0.x; sh_o_acc[ob_l+16u]=t0.y; sh_o_acc[ob_l+32u]=t0.z; sh_o_acc[ob_l+48u]=t0.w;"
                )
                ls.append(
                    f"{indent}      sh_o_acc[ob_l+64u]=t1.x; sh_o_acc[ob_l+80u]=t1.y; sh_o_acc[ob_l+96u]=t1.z; sh_o_acc[ob_l+112u]=t1.w;"
                )
                ls.append(f"{indent}  }} }}")
        else:
            for g in range(gqa_tile):
                ls.append(f"{indent}o0_{g} = metal::fma(float4(ob0_{g}) + pb_blk_{g}, beta_{g}, o0_{g});")
                ls.append(f"{indent}o1_{g} = metal::fma(float4(ob1_{g}) + pb_blk_{g}, beta_{g}, o1_{g});")
        return "\n".join(ls)

    hw_combine = ""
    if not use_sh_o_acc:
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
        sh_range_code = _emit_sink_hot_range_code(has_ragged)

        def _emit_bf16_16(k_name: str, v_name: str, start_var: str, end_var: str, base_var: str) -> str:
            ls = [
                f"        for (uint tok = {start_var} + sg_t; tok < {end_var}; tok += {sg_t}u) {{",
                f"            const size_t tb = {base_var} + size_t(tok) * 128u + d0;",
                f"            const float4 kf0 = float4(float({k_name}[tb+0u]), float({k_name}[tb+1u]), float({k_name}[tb+2u]), float({k_name}[tb+3u]));",
                f"            const float4 kf1 = float4(float({k_name}[tb+4u]), float({k_name}[tb+5u]), float({k_name}[tb+6u]), float({k_name}[tb+7u]));",
                f"            const float4 vf0 = float4(float({v_name}[tb+0u]), float({v_name}[tb+1u]), float({v_name}[tb+2u]), float({v_name}[tb+3u]));",
                f"            const float4 vf1 = float4(float({v_name}[tb+4u]), float({v_name}[tb+5u]), float({v_name}[tb+6u]), float({v_name}[tb+7u]));",
            ]
            for g in range(gqa_tile):
                if use_sh_q:
                    q0e, q1e, _ = _sh_q_expr(g)
                    q0_u, q1_u = f"float4({q0e})", f"float4({q1e})"
                else:
                    q0_u, q1_u = f"float4(q0_{g})", f"float4(q1_{g})"
                ls.append(f"            {{ const float4 dp = metal::fma({q1_u}, kf1, {q0_u} * kf0);")
                ls.append("              float sc = (dp.x + dp.y) + (dp.z + dp.w);")
                ls.append("              sc += simd_shuffle_xor(sc, 1); sc += simd_shuffle_xor(sc, 2);")
                ls.append("              sc += simd_shuffle_xor(sc, 4); sc += simd_shuffle_xor(sc, 8);")
                ls.append("              sc *= scale_log2e;")
                if use_sh_o_acc:
                    ls.append(
                        f"              const float m_old = simd_broadcast((lane == 0u) ? sh_ml[sg_slot*{ml_stride}u+{g * 2}u] : 0.0f, 0u);"
                    )
                    ls.append(
                        f"              const float l_old = simd_broadcast((lane == 0u) ? sh_ml[sg_slot*{ml_stride}u+{g * 2 + 1}u] : 0.0f, 0u);"
                    )
                    ls.append("              const float m_new = (l_old > 0.0f) ? metal::max(m_old, sc) : sc;")
                    ls.append("              const float alpha = (l_old > 0.0f) ? metal::exp2(m_old - m_new) : 0.0f;")
                    ls.append("              const float pv = metal::exp2(sc - m_new);")
                    ls.append("              const float l_new = metal::fma(l_old, alpha, pv);")
                    ls.append(
                        f"              if (lane == 0u) {{ sh_ml[sg_slot*{ml_stride}u+{g * 2}u] = m_new; "
                        f"sh_ml[sg_slot*{ml_stride}u+{g * 2 + 1}u] = l_new; }}"
                    )
                    ls.append("              if (hw == 0u) {")
                    ls.append(f"                  const uint ob0 = (sg_slot * {gqa_tile}u + {g}u) * 128u + sl;")
                    ls.append(
                        "                  float4 t0 = metal::fma(float4(sh_o_acc[ob0+0u], sh_o_acc[ob0+16u], sh_o_acc[ob0+32u], sh_o_acc[ob0+48u]), alpha, pv * vf0);"
                    )
                    ls.append(
                        "                  float4 t1 = metal::fma(float4(sh_o_acc[ob0+64u], sh_o_acc[ob0+80u], sh_o_acc[ob0+96u], sh_o_acc[ob0+112u]), alpha, pv * vf1);"
                    )
                    ls.append(
                        "                  sh_o_acc[ob0+0u]=t0.x; sh_o_acc[ob0+16u]=t0.y; sh_o_acc[ob0+32u]=t0.z; sh_o_acc[ob0+48u]=t0.w;"
                    )
                    ls.append(
                        "                  sh_o_acc[ob0+64u]=t1.x; sh_o_acc[ob0+80u]=t1.y; sh_o_acc[ob0+96u]=t1.z; sh_o_acc[ob0+112u]=t1.w;"
                    )
                    ls.append("              } }")
                else:
                    ls.append(f"              const float m_new = (l_{g} > 0.0f) ? metal::max(m_{g}, sc) : sc;")
                    ls.append(f"              const float alpha = (l_{g} > 0.0f) ? metal::exp2(m_{g} - m_new) : 0.0f;")
                    ls.append("              const float pv = metal::exp2(sc - m_new);")
                    ls.append(f"              l_{g} = metal::fma(l_{g}, alpha, pv); m_{g} = m_new;")
                    ls.append(f"              o0_{g} = metal::fma(o0_{g}, alpha, pv * vf0);")
                    ls.append(f"              o1_{g} = metal::fma(o1_{g}, alpha, pv * vf1); }}")
            ls.append("        }")
            return "\n".join(ls)

        sink_hot_code = f"""
    if (split_id == 0u && active_sq) {{
{sh_range_code}
        const uint sink_b = (params[12] == 1u) ? 0u : b_idx;
        const uint hot_b  = (params[13] == 1u) ? 0u : b_idx;
        const size_t sink_h_base = (size_t(sink_b) * params[2] + kv_h) * size_t(n_sinks_p) * 128u;
        const size_t hot_h_base  = (size_t(hot_b) * params[2] + kv_h) * size_t(n_hot_p) * 128u;
{_emit_bf16_16("Ksink", "Vsink", "sink_start", "sink_end", "sink_h_base")}
{_emit_bf16_16("Khot", "Vhot", "hot_start", "hot_end", "hot_h_base")}
    }}"""

    if use_sh_o_acc:
        reduce_and_store = _emit_reduce_and_store_sh_o(
            head_dim=128,
            gqa_tile=gqa_tile,
            n_reg_o=0,
            sg_q=sg_q,
            sg_t=sg_t,
            direct_out=direct_out,
            return_lse=return_lse,
            q_lane_var="sl",
            o_stride_lanes=16,
            o_head_floats=128,
            lane_zero_expr="sl == 0u",
            writer_guard_extra=" && hw == 0u",
        )
    else:
        reduce_and_store = _emit_reduce_and_store_reg(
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
    valid_q_expr = _emit_valid_q_range_code(has_sink_hot, has_ragged)
    tg_block = "\n".join(tg_decls)

    source = f"""
    const float scale_log2e = fparams[0];

    const uint lane = thread_index_in_simdgroup;
    const uint hw = lane >> 4;
    const uint sl = lane & 15u;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_q = sg % {sg_q}u;
    const uint sg_t = sg / {sg_q}u;
{tg_block}
{q_reg_decls}
    uint kv_h, kv_b, valid_q_start = 0u, valid_q_end = 0u, b_start, b_end;
    bool active_sq;
    {{
        const uint h_q_0    = params[1];
        const uint h_kv_0   = params[2];
        const uint n_gqa_t  = params[6];
        const uint n_sq_t   = params[7];
        const uint z_id     = threadgroup_position_in_grid.z;
        const uint sq_tile  = z_id % n_sq_t;
        const uint tmp1     = z_id / n_sq_t;
        const uint gqa_tile = tmp1 % n_gqa_t;
        const uint tmp2     = tmp1 / n_gqa_t;
        kv_h = tmp2 % h_kv_0;
        const uint b_idx = tmp2 / h_kv_0;
        kv_b = (params[11] == 1u) ? 0u : b_idx;
        const uint sq = sq_tile * {sg_q}u + sg_q;
        active_sq = (sq < params[3]);
        const uint q_h0 = kv_h * (h_q_0 / h_kv_0) + gqa_tile * {gqa_tile}u;
        const uint d0 = sl * 8u;
{q_load_block}
{valid_q_expr}
        const uint valid_q_span = (valid_q_end > valid_q_start) ? (valid_q_end - valid_q_start) : 0u;
        const uint n_blocks_all = (valid_q_span + 31u) >> 5;
        const uint blk_chunk = (n_blocks_all + params[5] - 1u) / params[5];
        const uint split_id = threadgroup_position_in_grid.y;
        b_start = split_id * blk_chunk;
        b_end = min(b_start + blk_chunk, n_blocks_all);
    }}
    const uint grp = sl >> 3;
{state_decls}

    if (active_sq) {{
        for (uint bi = b_start + sg_t; bi < b_end; bi += {sg_t}u) {{
            const uint tok0 = valid_q_start + (bi << 5);
            if (tok0 >= valid_q_end) break;
            if (tok0 + 32u <= valid_q_end) {{
{s_lane_decls}
{_emit_k_phase(False, "                ")}
{_emit_block32_v(False, "                ")}
            }} else {{
                const uint valid_n = valid_q_end - tok0;
                const uint n_pairs = (valid_n + 1u) >> 1;
{s_lane_decls}
{_emit_k_phase(True, "                ")}
{_emit_block32_v(True, "                ")}
            }}
        }}
    }}

{hw_combine}
    const uint split_id = threadgroup_position_in_grid.y;
    uint b_idx, sq, q_h0;
    {{
        const uint h_q_0    = params[1];
        const uint h_kv_0   = params[2];
        const uint n_gqa_t  = params[6];
        const uint n_sq_t   = params[7];
        const uint z_id     = threadgroup_position_in_grid.z;
        const uint sq_tile  = z_id % n_sq_t;
        const uint tmp1     = z_id / n_sq_t;
        const uint gqa_tile = tmp1 % n_gqa_t;
        const uint tmp2     = tmp1 / n_gqa_t;
        b_idx = tmp2 / h_kv_0;
        sq    = sq_tile * {sg_q}u + sg_q;
        q_h0  = kv_h * (h_q_0 / h_kv_0) + gqa_tile * {gqa_tile}u;
    }}
    const uint d0 = sl * 8u;
{sink_hot_code}
{reduce_and_store}
    """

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
    """Zero-spill Stage-2 Split-K exp2 reduction (scalar accumulators + on-the-fly weights, supports `sp=64`)."""
    elems = head_dim // 32
    acc_decls = "    " + " ".join(f"float acc_{i} = 0.0f;" for i in range(elems))
    acc_fmas = "\n".join(f"        acc_{i} = metal::fma(o_part[ob + {i}u], ws, acc_{i});" for i in range(elems))
    out_stores = "\n".join(f"    out[out_b + {i}u] = T(acc_{i} * inv_l);" for i in range(elems))
    lse_store = (
        "    if (lane == 0u) { lse[row] = (l_tot > 0.0f) ? (m_all + metal::log2(l_tot)) : -1e38f; }\n"
        if return_lse
        else ""
    )
    unroll_hint = "    #pragma unroll\n" if num_splits <= 8 else ""
    source = f"""
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint d0 = lane * {elems}u;

    const size_t base_ml = size_t(row) * {num_splits}u;
    float m_all = -INFINITY;
{unroll_hint}    for (uint s = 0u; s < {num_splits}u; ++s) {{
        if (l_part[base_ml + s] > 0.0f) {{
            m_all = metal::max(m_all, m_part[base_ml + s]);
        }}
    }}

    float l_tot = 0.0f;
{acc_decls}
{unroll_hint}    for (uint s = 0u; s < {num_splits}u; ++s) {{
        const float ls = l_part[base_ml + s];
        if (ls <= 0.0f) continue;
        const float ws = metal::exp2(m_part[base_ml + s] - m_all);
        l_tot = metal::fma(ls, ws, l_tot);
        const size_t ob = (base_ml + s) * {head_dim}u + d0;
{acc_fmas}
    }}
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
{lse_store}    const size_t out_b = size_t(row) * {head_dim}u + d0;
{out_stores}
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
    # - D=128 GQA=8 Q4 @ B=1, L=4K stays gated to L>=8192, Q8, Sink+Hot, or ragged;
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
    num_sg: int | None = None,
    block_t: int | None = None,
) -> mx.array | tuple[mx.array, mx.array]:
    """Single-pass Split-K GQA-sharing Metal FlashDecoding over packed `g64` quantized `(K_q, V_q)`.

    Supports:
      - Zero-spill (`0 B` Mach-O field-14) GQA tile sharing (`gqa_tile <= 4`) across `D=128/256`.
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

    sg_q, sg_t, eff_block_t = _resolve_sg_and_block(
        head_dim=d,
        gqa_tile=gqa_tile,
        s_len=s_len,
        num_sg=num_sg,
        block_t=block_t,
        v_bits=v_bits,
    )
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
        _choose_num_splits(
            b,
            h_kv,
            s_len,
            l_len,
            n_gqa_tiles=n_gqa_tiles,
            head_dim=d,
            num_sg=eff_sg,
            block_t=eff_block_t,
        )
        if num_splits is None
        else max(1, _require_int_param(num_splits, "num_splits"))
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

    stage1_lse = return_lse and direct_out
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
            stage1_lse,
        )
    else:
        kern = _build_flash_decode_d256_kernel(
            k_bits,
            v_bits,
            gqa_tile,
            sg_q,
            sg_t,
            eff_block_t,
            has_sink_hot,
            has_ragged,
            direct_out,
            stage1_lse,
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
