"""Zero-dequant Split-K GQA-sharing Metal FlashDecoding for packed quantized KV caches (`fs-1dob`).

Implements single-pass `Q @ K_q^T -> online softmax -> probs @ V_q` directly over packed
`group_size=64` affine quantized KV caches (`k_bits in {4, 8}`, `v_bits in {3, 4, 8}`) with:
  - Zero `[B, H_q, s_len, L]` scores/probs DRAM roundtrip
  - True GQA head sharing in registers (`gqa_tile <= 4` -> zero register spills on `D=128/256`)
  - Centered Magic Bit-OR IEEE-FP16 unpacking (`0x6400 | nib`, `0x5400 | byte`) & branchless `Q3`
  - Dual-issue `half4` inner K-dot & two-level local-block `half4 -> float4` V-accumulation
  - FOSCAR affine folding (arXiv:2611.09722) on both K and V (per-group scales/biases applied once)
  - SIMD-lane-distributed Block-16/32 lazy `exp2` rescaling (arXiv:2611.29092)
  - 2-token-per-SIMD `D=128` specialization for full 128B cache-line coalescing
  - Zero-copy strided `QuantizedKVCache` slices (`ensure_row_contiguous=False`)
  - Optional inline BF16 Sink+Hot window merged inside `split_id == 0` (`fs-hnqq`, zero extra launch)
  - Native `metal::bfloat` loads on Apple10 and zero small-buffer `device*` pointer casts
"""

from __future__ import annotations

from functools import lru_cache
import os
import re
from typing import Any

import mlx.core as mx

LOG2E: float = 1.4426950408889634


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


def _choose_num_splits(b: int, h_kv: int, s_len: int, l_len: int, *, n_gqa_tiles: int = 1) -> int:
    """Adaptive Split-K selector maximizing Apple Silicon GPU occupancy."""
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


@lru_cache(maxsize=128)
def _build_flash_decode_d256_kernel(
    k_bits: int,
    v_bits: int,
    gqa_tile: int,
    sg_q: int,
    sg_t: int,
    block_t: int,
    has_sink_hot: bool,
) -> Any:
    """Single-pass Split-K GQA-sharing `D=256` FlashDecoding kernel (FOSCAR + Block-16 lazy `exp2`)."""
    head_dim = 256
    elems = 8
    num_sg = sg_q * sg_t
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

    def _emit_score_tok(tok_var: str, r_var: str, indent: str) -> str:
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

        if is_partial:
            ls.append(f"{indent}for (uint r = 0u; r < valid_n; ++r) {{")
        else:
            if block_t <= 8:
                ls.append(f"{indent}#pragma unroll")
            ls.append(f"{indent}for (uint r = 0u; r < {block_t}u; ++r) {{")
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
        for g in range(gqa_tile):
            ls.append(f"{indent}    const float pv_{g} = simd_shuffle(p_loc_{g}, ushort(r));")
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
        def _emit_bf16_loop(k_name: str, v_name: str, len_var: str, base_var: str) -> str:
            lines = [
                f"        for (uint tok = sg_t; tok < {len_var}; tok += {sg_t}u) {{",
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
        const uint n_sinks = params[9];
        const uint n_hot   = params[10];
        const uint l_tot   = n_sinks + L_LEN + n_hot;
        const uint valid_tot = (is_causal != 0u) ? (l_tot - S_LEN + sq + 1u) : l_tot;
        const uint valid_sinks = min(n_sinks, valid_tot);
        const uint valid_hot = (valid_tot > n_sinks + L_LEN) ? min(n_hot, valid_tot - n_sinks - L_LEN) : 0u;
        const size_t sink_h_base = (size_t(b_idx) * H_KV + kv_h) * size_t(n_sinks) * 256u;
        const size_t hot_h_base  = (size_t(b_idx) * H_KV + kv_h) * size_t(n_hot) * 256u;
{_emit_bf16_loop("Ksink", "Vsink", "valid_sinks", "sink_h_base")}
{_emit_bf16_loop("Khot", "Vhot", "valid_hot", "hot_h_base")}
    }}
        """

    if sg_t == 1:
        st_l = ["    if (active_sq) {"]
        for g in range(gqa_tile):
            st_l.append(
                f"        const size_t slot_{g} = ((size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq) * NUM_SPLITS + split_id;"
            )
            st_l.append(f"        if (lane == 0u) {{ m_out[slot_{g}] = m_{g}; l_out[slot_{g}] = l_{g}; }}")
            st_l.append(f"        const size_t ob_{g} = slot_{g} * 256u + d0;")
            st_l.append(f"        o_out[ob_{g}+0u] = o0_{g}.x; o_out[ob_{g}+1u] = o0_{g}.y; o_out[ob_{g}+2u] = o0_{g}.z; o_out[ob_{g}+3u] = o0_{g}.w;")
            st_l.append(f"        o_out[ob_{g}+4u] = o1_{g}.x; o_out[ob_{g}+5u] = o1_{g}.y; o_out[ob_{g}+6u] = o1_{g}.z; o_out[ob_{g}+7u] = o1_{g}.w;")
        st_l.append("    }")
        reduce_and_store = "\n".join(st_l)
    else:
        r_l = [
            f"    threadgroup float sh_m[{num_sg}];",
            f"    threadgroup float sh_l[{num_sg}];",
            f"    threadgroup float sh_o[{num_sg * head_dim}];",
        ]
        for g in range(gqa_tile):
            r_l.append(f"    {{ // TG reduce g={g}")
            r_l.append(f"        const uint sg_slot = sg_q * {sg_t}u + sg_t;")
            r_l.append(f"        if (lane == 0u) {{ sh_m[sg_slot] = m_{g}; sh_l[sg_slot] = l_{g}; }}")
            r_l.append(f"        threadgroup float* dst_s = sh_o + sg_slot * 256u + d0;")
            r_l.append(f"        dst_s[0] = o0_{g}.x; dst_s[1] = o0_{g}.y; dst_s[2] = o0_{g}.z; dst_s[3] = o0_{g}.w;")
            r_l.append(f"        dst_s[4] = o1_{g}.x; dst_s[5] = o1_{g}.y; dst_s[6] = o1_{g}.z; dst_s[7] = o1_{g}.w;")
            r_l.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
            r_l.append("        if (sg_t == 0u && active_sq) {")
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
            r_l.append(
                f"            const size_t out_slot = ((size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq) * NUM_SPLITS + split_id;"
            )
            r_l.append("            if (lane == 0u) { m_out[out_slot] = m_all; l_out[out_slot] = l_all; }")
            r_l.append("            const size_t ob = out_slot * 256u + d0;")
            for i in range(elems):
                r_l.append(f"            float acc_{i} = 0.0f;")
                r_l.append("            #pragma unroll")
                r_l.append(f"            for (uint s = 0u; s < {sg_t}u; ++s) acc_{i} = metal::fma(sh_o[(q_off + s) * 256u + d0 + {i}u], w_sg[s], acc_{i});")
                r_l.append(f"            o_out[ob + {i}u] = acc_{i};")
            r_l.append("        }")
            if g + 1 < gqa_tile:
                r_l.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
            r_l.append("    }")
        reduce_and_store = "\n".join(r_l)

    if has_sink_hot:
        valid_q_expr = """
    const uint n_sinks_p = params[9];
    const uint n_hot_p   = params[10];
    const uint l_tot_p   = n_sinks_p + L_LEN + n_hot_p;
    const uint valid_tot_p = (is_causal != 0u) ? (l_tot_p - S_LEN + sq_clamped + 1u) : l_tot_p;
    const uint valid_q_len = (valid_tot_p > n_sinks_p) ? min(L_LEN, valid_tot_p - n_sinks_p) : 0u;
        """
    else:
        valid_q_expr = """
    const uint valid_q_len = (is_causal != 0u) ? (L_LEN - S_LEN + sq_clamped + 1u) : L_LEN;
        """

    k_unroll = "#pragma unroll\n                " if block_t <= 8 else ""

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
    const float scale_log2e = fparams[0];
    (void)B_SZ;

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

    const uint sq = sq_tile * {sg_q}u + sg_q;
    const bool active_sq = (sq < S_LEN);
    const uint sq_clamped = active_sq ? sq : 0u;
    const uint gqa_tot = H_Q / H_KV;
    const uint q_h0 = kv_h * gqa_tot + gqa_tile * {gqa_tile}u;

    const uint d0 = lane * 8u;
    const uint grp = lane >> 3u;
    {k_setup}
    {v_setup}

    const size_t kw_h_base   = size_t(b_idx) * size_t(Kw_strides[0]) + size_t(kv_h) * size_t(Kw_strides[1]);
    const size_t kw_t_stride = size_t(Kw_strides[2]);
    const size_t ks_h_base   = size_t(b_idx) * size_t(Ks_strides[0]) + size_t(kv_h) * size_t(Ks_strides[1]);
    const size_t ks_t_stride = size_t(Ks_strides[2]);
    const size_t kb_h_base   = size_t(b_idx) * size_t(Kb_strides[0]) + size_t(kv_h) * size_t(Kb_strides[1]);
    const size_t kb_t_stride = size_t(Kb_strides[2]);

    const size_t vw_h_base   = size_t(b_idx) * size_t(Vw_strides[0]) + size_t(kv_h) * size_t(Vw_strides[1]);
    const size_t vw_t_stride = size_t(Vw_strides[2]);
    const size_t vs_h_base   = size_t(b_idx) * size_t(Vs_strides[0]) + size_t(kv_h) * size_t(Vs_strides[1]);
    const size_t vs_t_stride = size_t(Vs_strides[2]);
    const size_t vb_h_base   = size_t(b_idx) * size_t(Vb_strides[0]) + size_t(kv_h) * size_t(Vb_strides[1]);
    const size_t vb_t_stride = size_t(Vb_strides[2]);

{q_load_block}
{state_decls}
{valid_q_expr}

    const uint n_blocks_all = (L_LEN + {block_t}u - 1u) / {block_t}u;
    const uint blk_chunk = (n_blocks_all + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint b_start = split_id * blk_chunk;
    const uint b_end = min(b_start + blk_chunk, n_blocks_all);

    if (active_sq) {{
        for (uint bi = b_start + sg_t; bi < b_end; bi += {sg_t}u) {{
            const uint tok0 = bi * {block_t}u;
            if (tok0 >= valid_q_len) break;
            if (tok0 + {block_t}u <= valid_q_len) {{
{s_lane_decls}
                {k_unroll}for (uint r = 0u; r < {block_t}u; ++r) {{
                    const uint tok = tok0 + r;
{_emit_score_tok("tok", "r", "                    ")}
                }}
{_emit_block_softmax_and_v(False, "                ")}
            }} else {{
                const uint valid_n = valid_q_len - tok0;
{s_lane_decls}
                for (uint r = 0u; r < valid_n; ++r) {{
                    const uint tok = tok0 + r;
{_emit_score_tok("tok", "r", "                    ")}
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

    return mx.fast.metal_kernel(
        name=(
            f"fast_shared_kv_flash_dec_d256_k{k_bits}_v{v_bits}_gt{gqa_tile}"
            f"_sq{sg_q}_st{sg_t}_bt{block_t}_sh{int(has_sink_hot)}"
        ),
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        source=source,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=128)
def _build_flash_decode_d128_2tok_kernel(
    k_bits: int,
    v_bits: int,
    gqa_tile: int,
    sg_q: int,
    sg_t: int,
    has_sink_hot: bool,
) -> Any:
    """2-Token-Per-SIMD `D=128` FlashDecoding (`hw=0` even tok, `hw=1` odd tok; 16 lanes x 8 elems)."""
    num_sg = sg_q * sg_t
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

    def _emit_score_pair(tok_var: str, r_var: str, ok_cond: str | None, indent: str) -> str:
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

        if is_partial:
            ls.append(f"{indent}for (uint r = 0u; r < n_pairs; ++r) {{")
            ls.append(f"{indent}    const uint raw_tok = tok0 + (r << 1) + hw;")
            ls.append(f"{indent}    const uint tok = (raw_tok < valid_q_len) ? raw_tok : tok0;")
        else:
            ls.append(f"{indent}for (uint r = 0u; r < 16u; ++r) {{")
            ls.append(f"{indent}    const uint tok = tok0 + (r << 1) + hw;")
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
        ls.append(f"{indent}    const ushort src_lane = ushort((hw << 4) | r);")
        for g in range(gqa_tile):
            ls.append(f"{indent}    const float pv_{g} = simd_shuffle(p_loc_{g}, src_lane);")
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
        def _emit_bf16_16(k_name: str, v_name: str, len_var: str, base_var: str) -> str:
            ls = [
                f"        for (uint tok = sg_t; tok < {len_var}; tok += {sg_t}u) {{",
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
        const uint n_sinks = params[9];
        const uint n_hot   = params[10];
        const uint l_tot   = n_sinks + L_LEN + n_hot;
        const uint valid_tot = (is_causal != 0u) ? (l_tot - S_LEN + sq + 1u) : l_tot;
        const uint valid_sinks = min(n_sinks, valid_tot);
        const uint valid_hot = (valid_tot > n_sinks + L_LEN) ? min(n_hot, valid_tot - n_sinks - L_LEN) : 0u;
        const size_t sink_h_base = (size_t(b_idx) * H_KV + kv_h) * size_t(n_sinks) * 128u;
        const size_t hot_h_base  = (size_t(b_idx) * H_KV + kv_h) * size_t(n_hot) * 128u;
{_emit_bf16_16("Ksink", "Vsink", "valid_sinks", "sink_h_base")}
{_emit_bf16_16("Khot", "Vhot", "valid_hot", "hot_h_base")}
    }}
        """

    if sg_t == 1:
        st_l = ["    if (active_sq && hw == 0u) {"]
        for g in range(gqa_tile):
            st_l.append(
                f"        const size_t slot_{g} = ((size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq) * NUM_SPLITS + split_id;"
            )
            st_l.append(f"        if (sl == 0u) {{ m_out[slot_{g}] = m_{g}; l_out[slot_{g}] = l_{g}; }}")
            st_l.append(f"        const size_t ob_{g} = slot_{g} * 128u + d0;")
            st_l.append(f"        o_out[ob_{g}+0u] = o0_{g}.x; o_out[ob_{g}+1u] = o0_{g}.y; o_out[ob_{g}+2u] = o0_{g}.z; o_out[ob_{g}+3u] = o0_{g}.w;")
            st_l.append(f"        o_out[ob_{g}+4u] = o1_{g}.x; o_out[ob_{g}+5u] = o1_{g}.y; o_out[ob_{g}+6u] = o1_{g}.z; o_out[ob_{g}+7u] = o1_{g}.w;")
        st_l.append("    }")
        reduce_and_store = "\n".join(st_l)
    else:
        r_l = [
            f"    threadgroup float sh_m[{num_sg}];",
            f"    threadgroup float sh_l[{num_sg}];",
            f"    threadgroup float sh_o[{num_sg * 128}];",
        ]
        for g in range(gqa_tile):
            r_l.append(f"    {{ // TG reduce g={g}")
            r_l.append(f"        const uint sg_slot = sg_q * {sg_t}u + sg_t;")
            r_l.append("        if (hw == 0u) {")
            r_l.append(f"            if (sl == 0u) {{ sh_m[sg_slot] = m_{g}; sh_l[sg_slot] = l_{g}; }}")
            r_l.append(f"            threadgroup float* dst_s = sh_o + sg_slot * 128u + d0;")
            r_l.append(f"            dst_s[0] = o0_{g}.x; dst_s[1] = o0_{g}.y; dst_s[2] = o0_{g}.z; dst_s[3] = o0_{g}.w;")
            r_l.append(f"            dst_s[4] = o1_{g}.x; dst_s[5] = o1_{g}.y; dst_s[6] = o1_{g}.z; dst_s[7] = o1_{g}.w;")
            r_l.append("        }")
            r_l.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
            r_l.append("        if (sg_t == 0u && active_sq && hw == 0u) {")
            r_l.append(f"            const uint q_off = sg_q * {sg_t}u;")
            r_l.append("            float m_all = -1e38f;")
            r_l.append("            #pragma unroll")
            r_l.append(f"            for (uint s = 0u; s < {sg_t}u; ++s) if (sh_l[q_off + s] > 0.0f) m_all = metal::max(m_all, sh_m[q_off + s]);")
            r_l.append("            float l_all = 0.0f;")
            r_l.append(f"            float w_sg[{sg_t}];")
            r_l.append("            #pragma unroll")
            r_l.append(f"            for (uint s = 0u; s < {sg_t}u; ++s) {{")
            r_l.append("                float ls = sh_l[q_off + s];")
            r_l.append("                float w = (ls > 0.0f) ? metal::exp2(sh_m[q_off + s] - m_all) : 0.0f;")
            r_l.append("                w_sg[s] = w; l_all += ls * w;")
            r_l.append("            }")
            r_l.append(
                f"            const size_t out_slot = ((size_t(b_idx) * H_Q + (q_h0 + {g}u)) * S_LEN + sq) * NUM_SPLITS + split_id;"
            )
            r_l.append("            if (sl == 0u) { m_out[out_slot] = m_all; l_out[out_slot] = l_all; }")
            r_l.append("            const size_t ob = out_slot * 128u + d0;")
            for i in range(8):
                r_l.append(f"            float acc_{i} = 0.0f;")
                r_l.append("            #pragma unroll")
                r_l.append(f"            for (uint s = 0u; s < {sg_t}u; ++s) acc_{i} = metal::fma(sh_o[(q_off + s) * 128u + d0 + {i}u], w_sg[s], acc_{i});")
                r_l.append(f"            o_out[ob + {i}u] = acc_{i};")
            r_l.append("        }")
            if g + 1 < gqa_tile:
                r_l.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
            r_l.append("    }")
        reduce_and_store = "\n".join(r_l)

    s_lane_decls = "\n".join(f"                float s_lane_{g} = -1e38f;" for g in range(gqa_tile))
    if has_sink_hot:
        valid_q_expr = """
    const uint n_sinks_p = params[9];
    const uint n_hot_p   = params[10];
    const uint l_tot_p   = n_sinks_p + L_LEN + n_hot_p;
    const uint valid_tot_p = (is_causal != 0u) ? (l_tot_p - S_LEN + sq_clamped + 1u) : l_tot_p;
    const uint valid_q_len = (valid_tot_p > n_sinks_p) ? min(L_LEN, valid_tot_p - n_sinks_p) : 0u;
        """
    else:
        valid_q_expr = """
    const uint valid_q_len = (is_causal != 0u) ? (L_LEN - S_LEN + sq_clamped + 1u) : L_LEN;
        """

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
    const float scale_log2e = fparams[0];
    (void)B_SZ;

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

    const uint sq = sq_tile * {sg_q}u + sg_q;
    const bool active_sq = (sq < S_LEN);
    const uint sq_clamped = active_sq ? sq : 0u;
    const uint gqa_tot = H_Q / H_KV;
    const uint q_h0 = kv_h * gqa_tot + gqa_tile * {gqa_tile}u;

    const uint d0 = sl * 8u;
    const uint grp = sl >> 3;
    {k_setup}
    {v_setup}

    const size_t kw_h_base   = size_t(b_idx) * size_t(Kw_strides[0]) + size_t(kv_h) * size_t(Kw_strides[1]);
    const size_t kw_t_stride = size_t(Kw_strides[2]);
    const size_t ks_h_base   = size_t(b_idx) * size_t(Ks_strides[0]) + size_t(kv_h) * size_t(Ks_strides[1]);
    const size_t ks_t_stride = size_t(Ks_strides[2]);
    const size_t kb_h_base   = size_t(b_idx) * size_t(Kb_strides[0]) + size_t(kv_h) * size_t(Kb_strides[1]);
    const size_t kb_t_stride = size_t(Kb_strides[2]);

    const size_t vw_h_base   = size_t(b_idx) * size_t(Vw_strides[0]) + size_t(kv_h) * size_t(Vw_strides[1]);
    const size_t vw_t_stride = size_t(Vw_strides[2]);
    const size_t vs_h_base   = size_t(b_idx) * size_t(Vs_strides[0]) + size_t(kv_h) * size_t(Vs_strides[1]);
    const size_t vs_t_stride = size_t(Vs_strides[2]);
    const size_t vb_h_base   = size_t(b_idx) * size_t(Vb_strides[0]) + size_t(kv_h) * size_t(Vb_strides[1]);
    const size_t vb_t_stride = size_t(Vb_strides[2]);

{q_load_block}
{state_decls}
{valid_q_expr}

    const uint n_blocks_all = (L_LEN + 31u) >> 5;
    const uint blk_chunk = (n_blocks_all + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint b_start = split_id * blk_chunk;
    const uint b_end = min(b_start + blk_chunk, n_blocks_all);

    if (active_sq) {{
        for (uint bi = b_start + sg_t; bi < b_end; bi += {sg_t}u) {{
            const uint tok0 = bi << 5;
            if (tok0 >= valid_q_len) break;
            if (tok0 + 32u <= valid_q_len) {{
{s_lane_decls}
                for (uint r = 0u; r < 16u; ++r) {{
                    const uint tok = tok0 + (r << 1) + hw;
{_emit_score_pair("tok", "r", None, "                    ")}
                }}
{_emit_block32_v(False, "                ")}
            }} else {{
                const uint valid_n = valid_q_len - tok0;
                const uint n_pairs = (valid_n + 1u) >> 1;
{s_lane_decls}
                for (uint r = 0u; r < n_pairs; ++r) {{
                    const uint raw_tok = tok0 + (r << 1) + hw;
                    const bool t_ok = (raw_tok < valid_q_len);
                    const uint tok = t_ok ? raw_tok : tok0;
{_emit_score_pair("tok", "r", "t_ok", "                    ")}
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

    return mx.fast.metal_kernel(
        name=(
            f"fast_shared_kv_flash_dec_d128_2tok_k{k_bits}_v{v_bits}_gt{gqa_tile}"
            f"_sq{sg_q}_st{sg_t}_sh{int(has_sink_hot)}"
        ),
        input_names=in_names,
        output_names=["o_out", "m_out", "l_out"],
        source=source,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=64)
def _build_splitk_reduce_exp2_kernel(head_dim: int, num_splits: int) -> Any:
    elems = head_dim // 32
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
        name=f"fast_shared_kv_flash_dec_reduce_exp2_d{head_dim}_sp{num_splits}",
        input_names=["o_part", "m_part", "l_part"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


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
) -> bool:
    """Return True iff `flash_decode_quant_gqa_metal` is parity-safe and throughput-beneficial."""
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

    b, h_q, s_len, d = map(int, queries.shape)
    if b <= 0 or d not in (128, 256) or not (1 <= s_len <= 8):
        return False
    h_kv = int(q_keys[0].shape[1])
    l_len = int(q_keys[0].shape[2])
    if h_kv <= 0 or h_q % h_kv != 0 or l_len <= 0:
        return False
    if int(q_values[0].shape[2]) != l_len:
        return False

    n_sinks = int(k_sink_bf16.shape[2]) if k_sink_bf16 is not None else 0
    n_hot = int(k_hot_bf16.shape[2]) if k_hot_bf16 is not None else 0
    has_sink_hot = (n_sinks > 0) or (n_hot > 0)
    if (l_len + n_sinks + n_hot) < s_len:
        return False

    # Empirically calibrated dispatch gate (fs-1dob M5 ABBA):
    # - D=256 wins unconditionally (2.08x @ 4K -> 3.33x @ 64K Q4; 3.87x Q8).
    # - D=128 GQA=8 Q4 @ 4K is 0.91x vs MLX, so gate D=128 to L>=8192, Q8, or fused Sink+Hot.
    if d == 128 and not (l_len >= 8192 or k_bits == 8 or has_sink_hot):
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
    num_splits: int | None = None,
    num_sg: int = 8,
    block_t: int = 16,
) -> mx.array:
    """Single-pass Split-K GQA-sharing Metal FlashDecoding over packed `g64` quantized `(K_q, V_q)`."""
    if group_size != 64:
        raise ValueError(f"flash_decode_quant_gqa_metal requires group_size=64, got {group_size}")
    b, h_q, s_len, d = map(int, queries.shape)
    if d not in (128, 256):
        raise ValueError(f"flash_decode_quant_gqa_metal requires head_dim in (128, 256), got {d}")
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

    is_causal = 1 if (mask == "causal" and s_len > 1) else 0
    sp = (
        _choose_num_splits(b, h_kv, s_len, l_len, n_gqa_tiles=n_gqa_tiles)
        if num_splits is None
        else int(num_splits)
    )

    q_c = mx.contiguous(queries)
    if has_sink_hot:
        params = mx.array(
            [b, h_q, h_kv, s_len, l_len, sp, n_gqa_tiles, n_sq_tiles, is_causal, n_sinks, n_hot],
            dtype=mx.uint32,
        )
    else:
        params = mx.array(
            [b, h_q, h_kv, s_len, l_len, sp, n_gqa_tiles, n_sq_tiles, is_causal],
            dtype=mx.uint32,
        )
    fparams = mx.array([float(scale) * LOG2E], dtype=mx.float32)  # guard: allow-fp32

    if d == 128:
        kern = _build_flash_decode_d128_2tok_kernel(k_bits, v_bits, gqa_tile, sg_q, sg_t, has_sink_hot)
    else:
        kern = _build_flash_decode_d256_kernel(k_bits, v_bits, gqa_tile, sg_q, sg_t, int(block_t), has_sink_hot)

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

    rows = b * h_q * s_len
    z_grid = b * h_kv * n_gqa_tiles * n_sq_tiles
    o_part, m_part, l_part = kern(  # guard: allow-fp32
        inputs=inputs,
        output_shapes=[(rows, sp, d), (rows, sp), (rows, sp)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, eff_sg * sp, z_grid),
        threadgroup=(32, eff_sg, 1),
    )

    red = _build_splitk_reduce_exp2_kernel(d, sp)
    (out,) = red(
        inputs=[o_part, m_part, l_part],
        template=[("T", queries.dtype)],
        output_shapes=[(b, h_q, s_len, d)],
        output_dtypes=[queries.dtype],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
    )
    return out
