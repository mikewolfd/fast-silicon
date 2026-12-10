"""Attention over slot-major KV banks without gathering a new bank per query.

Supports both uncompressed `BF16`/`FP16` banks and MLX affine quantized `Q8 g64` / `Q4-QuaRot g64`
banks (`fs-efa0`), unpacking directly inside SIMD registers (`8` elems/lane, `grp = lane >> 3`)
with FP32 online softmax accumulation. For `q4_quarot`, inverse `FWHT-64` runs on the output
immediately before returning so callers apply `sigmoid(gate)` strictly post-inverse-FWHT.

`fs-appn` adds a `GQA=8`, `D=256`, `RATIO=4` head-shared TG-staged fast path (`8` simdgroups =
`8` GQA query heads per `kv_head`, `8.0 KiB` TG SRAM `sh_k[8][8][32] + sh_v[8][8][32]`, `TILE_K=8`
2-block tiles with block-wise FP32 online softmax, zero cross-simdgroup transpose buffer, and
adaptive Split-K for small `B * T <= 16`). Non-`(GQA=8, D=256, RATIO=4)` shapes route cleanly to
the general `_kernel` / `_quant_kernel` fallback.
"""

from functools import lru_cache

import mlx.core as mx

from fast_shared.kv_quant import get_hadamard_bank


@lru_cache(maxsize=1)
def _kernel():
    """General-shape BF16/FP16 fallback kernel (used when GQA != 8, D != 256, or RATIO != 4)."""
    return mx.fast.metal_kernel(
        name="qwen4_indexed_attention_prefill",
        input_names=["q", "k", "v", "slots", "ends", "padding", "blocks", "scale"],
        output_names=["out"],
        source=r"""
        constexpr int D = 256;
        constexpr int W = 32;
        constexpr int G = 32;
        constexpr int E = D / W;
        const int lane = thread_index_in_simdgroup;
        const int group = simdgroup_index_in_threadgroup;
        const int qt = threadgroup_position_in_grid.y;
        const int qh = threadgroup_position_in_grid.z;
        const int b = qt / q_shape[2], t = qt % q_shape[2];
        const int heads = q_shape[1], kv_heads = k_shape[2];
        const int kh = qh / (heads / kv_heads);
        const int start = padding[b], end = ends[qt];
        const int complete = max(0, end - start) / RATIO;
        const int keys = SPARSE ? min(complete, TOPK) * RATIO : max(0, end - start);
        const int tail = SPARSE ? max(0, end - start) - complete * RATIO : 0;
        const size_t base = size_t(slots[b]) * k_shape[1] * kv_heads * D + kh * D;
        const size_t qbase = ((size_t(b) * heads + qh) * q_shape[2] + t) * D;
        float qr[E], partial[E] = {0};
        for (int d = 0; d < E; ++d)
            qr[d] = float(q[qbase + lane * E + d]) * scale[0];

        float hi = -INFINITY, denom = 0.0f;
        // Leave the sparse tail on the first few groups, as in the reference.
        for (int i = group; i < keys + G; i += G) {
            int key;
            if (i < keys) {
                if (SPARSE && complete > TOPK) {
                    int block = blocks[qt * TOPK + i / RATIO];
                    if (block < 0) continue;
                    key = start + block * RATIO + i % RATIO;
                } else {
                    key = start + i;
                }
            } else {
                if (group >= tail) break;
                key = start + complete * RATIO + group;
            }
            const size_t offset = base + size_t(key) * kv_heads * D + lane * E;
            float dot = 0.0f;
            for (int d = 0; d < E; ++d)
                dot = metal::fma(qr[d], float(k[offset + d]), dot);
            dot = simd_sum(dot);
            float next = max(hi, dot);
            float keep = fast::exp(hi - next);
            float add = fast::exp(dot - next);
            denom = denom * keep + add;
            for (int d = 0; d < E; ++d)
                partial[d] = partial[d] * keep + add * float(v[offset + d]);
            hi = next;
        }

        threadgroup float maxima[G], totals[G], transposed[E / 2][W][G];
        if (lane == 0) {
            maxima[group] = hi;
            totals[group] = denom;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float factor = 0.0f, z = 0.0f;
        float maximum = simd_max(maxima[lane]);
        if (maximum != -INFINITY) {
            factor = fast::exp(maxima[lane] - maximum);
            z = simd_sum(totals[lane] * factor);
        }

        for (int base_d = 0; base_d < E; base_d += E / 2) {
            for (int d = 0; d < E / 2; ++d)
                transposed[d][lane][group] = partial[base_d + d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int d = 0; d < E / 2; ++d) {
                float value = simd_sum(transposed[d][group][lane] * factor);
                if (lane == 0)
                    out[(size_t(qt) * heads + qh) * D + group * E + base_d + d]
                        = T(z > 0 ? value / z : 0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """,
    )


@lru_cache(maxsize=8)
def _quant_kernel(bits: int, has_bf16_window: bool = False):
    """General-shape quantized (`Q8 g64` / `Q4 g64`) fallback & BF16 window overlay kernel (`fs-efa0`, `fs-8pru`)."""
    if bits not in (4, 8):
        raise ValueError(f"quantized indexed_prefill requires bits in (4, 8), got {bits}")
    use_win = bool(has_bf16_window)
    if bits == 8:
        stride_decls = """
        const int kv_heads = kw_shape[2];
        const int grp = lane >> 3;
        const size_t w_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 64u;
        const size_t s_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 4u;
        """
        q_load_k = """
            const size_t t_idx = size_t(key) * size_t(kv_heads) + size_t(kh);
            w_base = w_slot_base + t_idx * 64u + size_t(lane) * 2u;
            s_idx  = s_slot_base + t_idx * 4u + size_t(grp);
            const float ksc = float(ks[s_idx]);
            const float kbi = float(kb[s_idx]);
            const uint w0 = kw[w_base + 0u];
            const uint w1 = kw[w_base + 1u];
            dot = metal::fma(qr[0], metal::fma(float( w0        & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[1], metal::fma(float((w0 >>  8) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[2], metal::fma(float((w0 >> 16) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[3], metal::fma(float((w0 >> 24) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[4], metal::fma(float( w1        & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[5], metal::fma(float((w1 >>  8) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[6], metal::fma(float((w1 >> 16) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[7], metal::fma(float((w1 >> 24) & 0xFFu), ksc, kbi), dot);
        """
        q_acc_v = """
            const float vsc = float(vs[s_idx]);
            const float vbi = float(vb[s_idx]);
            const uint vw0 = vw[w_base + 0u];
            const uint vw1 = vw[w_base + 1u];
            partial[0] = metal::fma(partial[0], keep, add * metal::fma(float( vw0        & 0xFFu), vsc, vbi));
            partial[1] = metal::fma(partial[1], keep, add * metal::fma(float((vw0 >>  8) & 0xFFu), vsc, vbi));
            partial[2] = metal::fma(partial[2], keep, add * metal::fma(float((vw0 >> 16) & 0xFFu), vsc, vbi));
            partial[3] = metal::fma(partial[3], keep, add * metal::fma(float((vw0 >> 24) & 0xFFu), vsc, vbi));
            partial[4] = metal::fma(partial[4], keep, add * metal::fma(float( vw1        & 0xFFu), vsc, vbi));
            partial[5] = metal::fma(partial[5], keep, add * metal::fma(float((vw1 >>  8) & 0xFFu), vsc, vbi));
            partial[6] = metal::fma(partial[6], keep, add * metal::fma(float((vw1 >> 16) & 0xFFu), vsc, vbi));
            partial[7] = metal::fma(partial[7], keep, add * metal::fma(float((vw1 >> 24) & 0xFFu), vsc, vbi));
        """
    else:
        stride_decls = """
        const int kv_heads = kw_shape[2];
        const int grp = lane >> 3;
        const size_t w_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 32u;
        const size_t s_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 4u;
        """
        q_load_k = """
            const size_t t_idx = size_t(key) * size_t(kv_heads) + size_t(kh);
            w_idx = w_slot_base + t_idx * 32u + size_t(lane);
            s_idx = s_slot_base + t_idx * 4u + size_t(grp);
            const float ksc = float(ks[s_idx]);
            const float kbi = float(kb[s_idx]);
            const uint kw0 = kw[w_idx];
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                float kf = metal::fma(float((kw0 >> (d * 4u)) & 0xFu), ksc, kbi);
                dot = metal::fma(qr[d], kf, dot);
            }
        """
        q_acc_v = """
            const float vsc = float(vs[s_idx]);
            const float vbi = float(vb[s_idx]);
            const uint vw0 = vw[w_idx];
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                float vf = metal::fma(float((vw0 >> (d * 4u)) & 0xFu), vsc, vbi);
                partial[d] = metal::fma(partial[d], keep, add * vf);
            }
        """

    in_names = ["q", "kw", "ks", "kb", "vw", "vs", "vb", "slots", "ends", "padding", "blocks", "scale"]
    idx_decl = "size_t w_base = 0u; size_t s_idx = 0u;" if bits == 8 else "size_t w_idx = 0u; size_t s_idx = 0u;"
    if use_win:
        in_names = in_names + ["ksink", "vsink", "khot", "vhot", "sink_lens", "hot_starts", "hot_ends"]
        win_decls = """
        const int sink_len_b    = sink_lens[b];
        const int sink_end_tok  = start + sink_len_b;
        const int hot_start_tok = hot_starts[b];
        const int hot_end_tok   = hot_ends[b];
        const int n_sinks_cap   = ksink_shape[1];
        const int n_hot_cap     = khot_shape[1];
        const size_t sink_slot_base = size_t(slots[b]) * size_t(n_sinks_cap) * size_t(kv_heads) * D + size_t(kh) * D + size_t(lane) * E;
        const size_t hot_slot_base  = size_t(slots[b]) * size_t(n_hot_cap)   * size_t(kv_heads) * D + size_t(kh) * D + size_t(lane) * E;
        """
        load_k_and_dot = f"""
            const bool is_sink = (sink_len_b > 0) && (key >= start) && (key < sink_end_tok);
            const bool is_hot  = (!is_sink) && (hot_end_tok > hot_start_tok) && (key >= hot_start_tok) && (key < hot_end_tok);
            float dot = 0.0f;
            size_t bf_base = 0u;
            {idx_decl}
            if (is_sink) {{
                bf_base = sink_slot_base + size_t(key - start) * size_t(kv_heads) * D;
                #pragma unroll
                for (int d = 0; d < E; ++d)
                    dot = metal::fma(qr[d], float(ksink[bf_base + d]), dot);
            }} else if (is_hot) {{
                bf_base = hot_slot_base + size_t(key % n_hot_cap) * size_t(kv_heads) * D;
                #pragma unroll
                for (int d = 0; d < E; ++d)
                    dot = metal::fma(qr[d], float(khot[bf_base + d]), dot);
            }} else {{
                {q_load_k}
            }}
        """
        acc_v = f"""
            if (is_sink) {{
                #pragma unroll
                for (int d = 0; d < E; ++d)
                    partial[d] = metal::fma(partial[d], keep, add * float(vsink[bf_base + d]));
            }} else if (is_hot) {{
                #pragma unroll
                for (int d = 0; d < E; ++d)
                    partial[d] = metal::fma(partial[d], keep, add * float(vhot[bf_base + d]));
            }} else {{
                {q_acc_v}
            }}
        """
    else:
        win_decls = ""
        load_k_and_dot = f"float dot = 0.0f; {idx_decl}" + q_load_k
        acc_v = q_acc_v

    source = f"""
        constexpr int D = 256;
        constexpr int W = 32;
        constexpr int G = 32;
        constexpr int E = D / W;
        const int lane = thread_index_in_simdgroup;
        const int group = simdgroup_index_in_threadgroup;
        const int qt = threadgroup_position_in_grid.y;
        const int qh = threadgroup_position_in_grid.z;
        const int b = qt / q_shape[2], t = qt % q_shape[2];
        const int heads = q_shape[1];
        {stride_decls}
        const int kh = qh / (heads / kv_heads);
        const int start = padding[b], end = ends[qt];
        {win_decls}
        const int complete = max(0, end - start) / RATIO;
        const int keys = SPARSE ? min(complete, TOPK) * RATIO : max(0, end - start);
        const int tail = SPARSE ? max(0, end - start) - complete * RATIO : 0;
        const size_t qbase = ((size_t(b) * size_t(heads) + size_t(qh)) * size_t(q_shape[2]) + size_t(t)) * D;
        float qr[E], partial[E] = {{0}};
        #pragma unroll
        for (int d = 0; d < E; ++d)
            qr[d] = float(q[qbase + lane * E + d]) * scale[0];

        float hi = -INFINITY, denom = 0.0f;
        for (int i = group; i < keys + G; i += G) {{
            int key;
            if (i < keys) {{
                if (SPARSE && complete > TOPK) {{
                    int block = blocks[qt * TOPK + i / RATIO];
                    if (block < 0) continue;
                    key = start + block * RATIO + i % RATIO;
                }} else {{
                    key = start + i;
                }}
            }} else {{
                if (group >= tail) break;
                key = start + complete * RATIO + group;
            }}
            {load_k_and_dot}
            dot = simd_sum(dot);
            float next = max(hi, dot);
            float keep = fast::exp(hi - next);
            float add = fast::exp(dot - next);
            denom = denom * keep + add;
            {acc_v}
            hi = next;
        }}

        threadgroup float maxima[G], totals[G], transposed[E / 2][W][G];
        if (lane == 0) {{
            maxima[group] = hi;
            totals[group] = denom;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float factor = 0.0f, z = 0.0f;
        float maximum = simd_max(maxima[lane]);
        if (maximum != -INFINITY) {{
            factor = fast::exp(maxima[lane] - maximum);
            z = simd_sum(totals[lane] * factor);
        }}

        for (int base_d = 0; base_d < E; base_d += E / 2) {{
            for (int d = 0; d < E / 2; ++d)
                transposed[d][lane][group] = partial[base_d + d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int d = 0; d < E / 2; ++d) {{
                float value = simd_sum(transposed[d][group][lane] * factor);
                if (lane == 0)
                    out[(size_t(qt) * size_t(heads) + size_t(qh)) * D + group * E + base_d + d]
                        = T(z > 0 ? value / z : 0.0f);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    win_tag = "_win" if use_win else ""
    return mx.fast.metal_kernel(
        name=f"qwen4_indexed_attention_prefill_q{bits}_g64{win_tag}",
        input_names=in_names,
        output_names=["out"],
        source=source,
    )


@lru_cache(maxsize=2)
def _splitk_reduce_kernel():
    """Templated (`T` = bfloat16/float16) Split-K reduction over `[B*T*H_q, NUM_SPLITS, 256]`."""
    return mx.fast.metal_kernel(
        name="qwen4_indexed_prefill_splitk_reduce_d256",
        input_names=["o_part", "m_part", "l_part"],
        output_names=["out"],
        source=r"""
        constexpr int D = 256;
        constexpr int E = 8;
        const int lane = thread_index_in_simdgroup;
        const int row = thread_position_in_grid.y;
        const int d0 = lane * E;
        const size_t ml_base = size_t(row) * size_t(NUM_SPLITS);

        float m_all = -INFINITY;
        for (int s = 0; s < NUM_SPLITS; ++s) {
            if (l_part[ml_base + s] > 0.0f) {
                m_all = metal::max(m_all, m_part[ml_base + s]);
            }
        }

        float l_tot = 0.0f;
        float acc[E] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (m_all != -INFINITY) {
            for (int s = 0; s < NUM_SPLITS; ++s) {
                float ls = l_part[ml_base + s];
                if (ls <= 0.0f) continue;
                float ws = fast::exp(m_part[ml_base + s] - m_all);
                l_tot = metal::fma(ls, ws, l_tot);
                const size_t ob = (ml_base + size_t(s)) * D + size_t(d0);
                #pragma unroll
                for (int d = 0; d < E; ++d) {
                    acc[d] = metal::fma(o_part[ob + d], ws, acc[d]);
                }
            }
        }

        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const size_t out_base = size_t(row) * D + size_t(d0);
        #pragma unroll
        for (int d = 0; d < E; ++d) {
            out[out_base + d] = T(acc[d] * inv_l);
        }
        """,
    )


@lru_cache(maxsize=4)
def _gqa8_bf16_kernel(splitk: bool):
    """GQA-8 head-shared TG-staged (`8.0 KiB`, `TILE_K=8`, `256` threads) BF16/FP16 kernel (`fs-appn`)."""
    out_names = ["o_part", "m_part", "l_part"] if splitk else ["out"]
    if splitk:
        epilogue = """
        const size_t row = size_t(qt) * size_t(heads) + size_t(qh);
        const size_t slot = row * size_t(NUM_SPLITS) + size_t(split_id);
        if (lane == 0) {
            m_part[slot] = hi;
            l_part[slot] = denom;
        }
        const size_t ob = slot * 256u;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            o_part[ob + size_t(d * 32 + lane)] = partial[d];
        }
        """
    else:
        epilogue = """
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const size_t out_base = (size_t(qt) * size_t(heads) + size_t(qh)) * 256u;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            out[out_base + size_t(d * 32 + lane)] = T(partial[d] * inv_d);
        }
        """

    source = f"""
        constexpr int D = 256;
        constexpr int E = 8;
        const int lane = thread_index_in_simdgroup;
        const int sg = simdgroup_index_in_threadgroup;
        const int split_id = threadgroup_position_in_grid.y;
        const int qtkh = threadgroup_position_in_grid.z;
        const int heads = q_shape[1];
        const int t_len = q_shape[2];
        const int qt = qtkh / KV_HEADS;
        const int kh = qtkh % KV_HEADS;
        const int b = qt / t_len;
        const int t = qt % t_len;
        const int qh = kh * 8 + sg;
        const int kv_heads = k_shape[2];
        const size_t slot_base = size_t(slots[b]) * size_t(k_shape[1]) * size_t(kv_heads) * 256u;

        const int start = padding[b];
        const int end = ends[qt];
        const int n_valid = max(0, end - start);
        const int complete = n_valid / 4;
        const int tail = SPARSE ? (n_valid - complete * 4) : 0;

        const size_t qbase = ((size_t(b) * size_t(heads) + size_t(qh)) * size_t(t_len) + size_t(t)) * D;
        const float sc = scale[0];
        float qr[E];
        float partial[E] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int d = 0; d < E; ++d) {{
            qr[d] = float(q[qbase + size_t(d * 32 + lane)]) * sc;
        }}

        float hi = -INFINITY;
        float denom = 0.0f;

        // 8 * 8 * 32 * 2 B = 4 KiB K + 4 KiB V = 8.0 KiB total TG SRAM (0 bank conflicts)
        threadgroup T sh_k[8][8][32];
        threadgroup T sh_v[8][8][32];

        if (SPARSE && complete > TOPK) {{
            const int chunk_b = (TOPK + NUM_SPLITS - 1) / NUM_SPLITS;
            const int b_start = split_id * chunk_b;
            const int b_end = min(b_start + chunk_b, TOPK);
            const size_t blk_row = size_t(qt) * size_t(TOPK);

            for (int bi = b_start; bi < b_end; bi += 2) {{
                const int blk0 = blocks[blk_row + size_t(bi)];
                const int blk1 = (bi + 1 < b_end) ? blocks[blk_row + size_t(bi + 1)] : -1;
                if (blk0 < 0 && blk1 < 0) continue;

                const int my_blk = (sg < 4) ? blk0 : blk1;
                const int my_r = sg & 3;
                if (my_blk >= 0) {{
                    const int key_idx = start + my_blk * 4 + my_r;
                    const size_t off = slot_base + (size_t(key_idx) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(lane);
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        sh_k[sg][d][lane] = k[off + size_t(d) * 32u];
                        sh_v[sg][d][lane] = v[off + size_t(d) * 32u];
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (blk0 >= 0 && blk1 >= 0) {{
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        const float qv = qr[d];
                        s0 = metal::fma(qv, float(sh_k[0][d][lane]), s0);
                        s1 = metal::fma(qv, float(sh_k[1][d][lane]), s1);
                        s2 = metal::fma(qv, float(sh_k[2][d][lane]), s2);
                        s3 = metal::fma(qv, float(sh_k[3][d][lane]), s3);
                        s4 = metal::fma(qv, float(sh_k[4][d][lane]), s4);
                        s5 = metal::fma(qv, float(sh_k[5][d][lane]), s5);
                        s6 = metal::fma(qv, float(sh_k[6][d][lane]), s6);
                        s7 = metal::fma(qv, float(sh_k[7][d][lane]), s7);
                    }}
                    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
                    s4 = simd_sum(s4); s5 = simd_sum(s5); s6 = simd_sum(s6); s7 = simd_sum(s7);

                    const float m03 = metal::max(metal::max(s0, s1), metal::max(s2, s3));
                    const float m47 = metal::max(metal::max(s4, s5), metal::max(s6, s7));
                    const float next = metal::max(hi, metal::max(m03, m47));
                    const float keep = (denom > 0.0f) ? fast::exp(hi - next) : 0.0f;
                    const float p0 = fast::exp(s0 - next), p1 = fast::exp(s1 - next);
                    const float p2 = fast::exp(s2 - next), p3 = fast::exp(s3 - next);
                    const float p4 = fast::exp(s4 - next), p5 = fast::exp(s5 - next);
                    const float p6 = fast::exp(s6 - next), p7 = fast::exp(s7 - next);
                    denom = metal::fma(denom, keep, ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)));
                    hi = next;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        float acc = partial[d] * keep;
                        acc = metal::fma(p0, float(sh_v[0][d][lane]), acc);
                        acc = metal::fma(p1, float(sh_v[1][d][lane]), acc);
                        acc = metal::fma(p2, float(sh_v[2][d][lane]), acc);
                        acc = metal::fma(p3, float(sh_v[3][d][lane]), acc);
                        acc = metal::fma(p4, float(sh_v[4][d][lane]), acc);
                        acc = metal::fma(p5, float(sh_v[5][d][lane]), acc);
                        acc = metal::fma(p6, float(sh_v[6][d][lane]), acc);
                        acc = metal::fma(p7, float(sh_v[7][d][lane]), acc);
                        partial[d] = acc;
                    }}
                }} else {{
                    const int base_s = (blk0 >= 0) ? 0 : 4;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        const float qv = qr[d];
                        s0 = metal::fma(qv, float(sh_k[base_s + 0][d][lane]), s0);
                        s1 = metal::fma(qv, float(sh_k[base_s + 1][d][lane]), s1);
                        s2 = metal::fma(qv, float(sh_k[base_s + 2][d][lane]), s2);
                        s3 = metal::fma(qv, float(sh_k[base_s + 3][d][lane]), s3);
                    }}
                    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
                    const float next = metal::max(hi, metal::max(metal::max(s0, s1), metal::max(s2, s3)));
                    const float keep = (denom > 0.0f) ? fast::exp(hi - next) : 0.0f;
                    const float p0 = fast::exp(s0 - next), p1 = fast::exp(s1 - next);
                    const float p2 = fast::exp(s2 - next), p3 = fast::exp(s3 - next);
                    denom = metal::fma(denom, keep, (p0 + p1) + (p2 + p3));
                    hi = next;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        float acc = partial[d] * keep;
                        acc = metal::fma(p0, float(sh_v[base_s + 0][d][lane]), acc);
                        acc = metal::fma(p1, float(sh_v[base_s + 1][d][lane]), acc);
                        acc = metal::fma(p2, float(sh_v[base_s + 2][d][lane]), acc);
                        acc = metal::fma(p3, float(sh_v[base_s + 3][d][lane]), acc);
                        partial[d] = acc;
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            if (split_id == 0 && tail > 0) {{
                const int tail_base = start + complete * 4;
                if (sg < tail) {{
                    const int key_idx = tail_base + sg;
                    const size_t off = slot_base + (size_t(key_idx) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(lane);
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        sh_k[sg][d][lane] = k[off + size_t(d) * 32u];
                        sh_v[sg][d][lane] = v[off + size_t(d) * 32u];
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int r = 0; r < tail; ++r) {{
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        dot = metal::fma(qr[d], float(sh_k[r][d][lane]), dot);
                    }}
                    dot = simd_sum(dot);
                    const float next = metal::max(hi, dot);
                    const float keep = (denom > 0.0f) ? fast::exp(hi - next) : 0.0f;
                    const float add = fast::exp(dot - next);
                    denom = metal::fma(denom, keep, add);
                    hi = next;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        partial[d] = metal::fma(partial[d], keep, add * float(sh_v[r][d][lane]));
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }} else {{
            const int chunk_k = (n_valid + NUM_SPLITS - 1) / NUM_SPLITS;
            const int k_start = split_id * chunk_k;
            const int k_end = min(k_start + chunk_k, n_valid);
            for (int k0 = k_start; k0 < k_end; k0 += 8) {{
                const int rem = min(8, k_end - k0);
                if (sg < rem) {{
                    const int key_idx = start + k0 + sg;
                    const size_t off = slot_base + (size_t(key_idx) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(lane);
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        sh_k[sg][d][lane] = k[off + size_t(d) * 32u];
                        sh_v[sg][d][lane] = v[off + size_t(d) * 32u];
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int r = 0; r < rem; ++r) {{
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        dot = metal::fma(qr[d], float(sh_k[r][d][lane]), dot);
                    }}
                    dot = simd_sum(dot);
                    const float next = metal::max(hi, dot);
                    const float keep = (denom > 0.0f) ? fast::exp(hi - next) : 0.0f;
                    const float add = fast::exp(dot - next);
                    denom = metal::fma(denom, keep, add);
                    hi = next;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        partial[d] = metal::fma(partial[d], keep, add * float(sh_v[r][d][lane]));
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}

        {epilogue}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_indexed_prefill_gqa8_bf16_sk{int(splitk)}",
        input_names=["q", "k", "v", "slots", "ends", "padding", "blocks", "scale"],
        output_names=out_names,
        source=source,
    )


@lru_cache(maxsize=8)
def _gqa8_quant_kernel(bits: int, splitk: bool):
    """GQA-8 head-shared TG-staged (`8.0 KiB` half, `TILE_K=8`, `256` threads) `Q8`/`Q4` kernel (`fs-appn`)."""
    if bits not in (4, 8):
        raise ValueError(f"quantized indexed_prefill requires bits in (4, 8), got {bits}")
    out_names = ["o_part", "m_part", "l_part"] if splitk else ["out"]

    if bits == 8:
        stride_decls = """
        const int kv_heads = kw_shape[2];
        const size_t w_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 64u;
        const size_t s_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 4u;
        """
        load_kv = """
            const size_t t_idx = size_t(key_idx) * size_t(kv_heads) + size_t(kh);
            const size_t w_base = w_slot_base + t_idx * 64u + size_t(lane) * 2u;
            const size_t s_idx  = s_slot_base + t_idx * 4u + size_t(lane >> 3);
            const float ksc = float(ks[s_idx]);
            const float kbi = float(kb[s_idx]);
            const uint kw0 = kw[w_base + 0u];
            const uint kw1 = kw[w_base + 1u];
            sh_k[sg][0][lane] = half(metal::fma(float( kw0        & 0xFFu), ksc, kbi));
            sh_k[sg][1][lane] = half(metal::fma(float((kw0 >>  8) & 0xFFu), ksc, kbi));
            sh_k[sg][2][lane] = half(metal::fma(float((kw0 >> 16) & 0xFFu), ksc, kbi));
            sh_k[sg][3][lane] = half(metal::fma(float((kw0 >> 24) & 0xFFu), ksc, kbi));
            sh_k[sg][4][lane] = half(metal::fma(float( kw1        & 0xFFu), ksc, kbi));
            sh_k[sg][5][lane] = half(metal::fma(float((kw1 >>  8) & 0xFFu), ksc, kbi));
            sh_k[sg][6][lane] = half(metal::fma(float((kw1 >> 16) & 0xFFu), ksc, kbi));
            sh_k[sg][7][lane] = half(metal::fma(float((kw1 >> 24) & 0xFFu), ksc, kbi));

            const float vsc = float(vs[s_idx]);
            const float vbi = float(vb[s_idx]);
            const uint vw0 = vw[w_base + 0u];
            const uint vw1 = vw[w_base + 1u];
            sh_v[sg][0][lane] = half(metal::fma(float( vw0        & 0xFFu), vsc, vbi));
            sh_v[sg][1][lane] = half(metal::fma(float((vw0 >>  8) & 0xFFu), vsc, vbi));
            sh_v[sg][2][lane] = half(metal::fma(float((vw0 >> 16) & 0xFFu), vsc, vbi));
            sh_v[sg][3][lane] = half(metal::fma(float((vw0 >> 24) & 0xFFu), vsc, vbi));
            sh_v[sg][4][lane] = half(metal::fma(float( vw1        & 0xFFu), vsc, vbi));
            sh_v[sg][5][lane] = half(metal::fma(float((vw1 >>  8) & 0xFFu), vsc, vbi));
            sh_v[sg][6][lane] = half(metal::fma(float((vw1 >> 16) & 0xFFu), vsc, vbi));
            sh_v[sg][7][lane] = half(metal::fma(float((vw1 >> 24) & 0xFFu), vsc, vbi));
        """
    else:
        stride_decls = """
        const int kv_heads = kw_shape[2];
        const size_t w_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 32u;
        const size_t s_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 4u;
        """
        load_kv = """
            const size_t t_idx = size_t(key_idx) * size_t(kv_heads) + size_t(kh);
            const size_t w_idx = w_slot_base + t_idx * 32u + size_t(lane);
            const size_t s_idx = s_slot_base + t_idx * 4u + size_t(lane >> 3);
            const float ksc = float(ks[s_idx]);
            const float kbi = float(kb[s_idx]);
            const uint kw0 = kw[w_idx];
            const float vsc = float(vs[s_idx]);
            const float vbi = float(vb[s_idx]);
            const uint vw0 = vw[w_idx];
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                sh_k[sg][d][lane] = half(metal::fma(float((kw0 >> (d * 4u)) & 0xFu), ksc, kbi));
                sh_v[sg][d][lane] = half(metal::fma(float((vw0 >> (d * 4u)) & 0xFu), vsc, vbi));
            }
        """

    if splitk:
        epilogue = """
        const size_t row = size_t(qt) * size_t(heads) + size_t(qh);
        const size_t slot = row * size_t(NUM_SPLITS) + size_t(split_id);
        if (lane == 0) {
            m_part[slot] = hi;
            l_part[slot] = denom;
        }
        const size_t ob = slot * 256u + size_t(lane) * 8u;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            o_part[ob + d] = partial[d];
        }
        """
    else:
        epilogue = """
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const size_t out_base = (size_t(qt) * size_t(heads) + size_t(qh)) * 256u + size_t(lane) * 8u;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            out[out_base + d] = T(partial[d] * inv_d);
        }
        """

    source = f"""
        constexpr int D = 256;
        constexpr int E = 8;
        const int lane = thread_index_in_simdgroup;
        const int sg = simdgroup_index_in_threadgroup;
        const int split_id = threadgroup_position_in_grid.y;
        const int qtkh = threadgroup_position_in_grid.z;
        const int heads = q_shape[1];
        const int t_len = q_shape[2];
        const int qt = qtkh / KV_HEADS;
        const int kh = qtkh % KV_HEADS;
        const int b = qt / t_len;
        const int t = qt % t_len;
        const int qh = kh * 8 + sg;
        {stride_decls}
        const int start = padding[b];
        const int end = ends[qt];
        const int n_valid = max(0, end - start);
        const int complete = n_valid / 4;
        const int tail = SPARSE ? (n_valid - complete * 4) : 0;

        const size_t qbase = ((size_t(b) * size_t(heads) + size_t(qh)) * size_t(t_len) + size_t(t)) * D + size_t(lane) * 8u;
        const float sc = scale[0];
        float qr[E];
        float partial[E] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int d = 0; d < E; ++d) {{
            qr[d] = float(q[qbase + d]) * sc;
        }}

        float hi = -INFINITY;
        float denom = 0.0f;

        // 8 * 8 * 32 * 2 B = 4 KiB K + 4 KiB V = 8.0 KiB total TG SRAM (0 bank conflicts)
        threadgroup half sh_k[8][8][32];
        threadgroup half sh_v[8][8][32];

        if (SPARSE && complete > TOPK) {{
            const int chunk_b = (TOPK + NUM_SPLITS - 1) / NUM_SPLITS;
            const int b_start = split_id * chunk_b;
            const int b_end = min(b_start + chunk_b, TOPK);
            const size_t blk_row = size_t(qt) * size_t(TOPK);

            for (int bi = b_start; bi < b_end; bi += 2) {{
                const int blk0 = blocks[blk_row + size_t(bi)];
                const int blk1 = (bi + 1 < b_end) ? blocks[blk_row + size_t(bi + 1)] : -1;
                if (blk0 < 0 && blk1 < 0) continue;

                const int my_blk = (sg < 4) ? blk0 : blk1;
                if (my_blk >= 0) {{
                    const int key_idx = start + my_blk * 4 + (sg & 3);
                    {load_kv}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (blk0 >= 0 && blk1 >= 0) {{
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        const float qv = qr[d];
                        s0 = metal::fma(qv, float(sh_k[0][d][lane]), s0);
                        s1 = metal::fma(qv, float(sh_k[1][d][lane]), s1);
                        s2 = metal::fma(qv, float(sh_k[2][d][lane]), s2);
                        s3 = metal::fma(qv, float(sh_k[3][d][lane]), s3);
                        s4 = metal::fma(qv, float(sh_k[4][d][lane]), s4);
                        s5 = metal::fma(qv, float(sh_k[5][d][lane]), s5);
                        s6 = metal::fma(qv, float(sh_k[6][d][lane]), s6);
                        s7 = metal::fma(qv, float(sh_k[7][d][lane]), s7);
                    }}
                    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
                    s4 = simd_sum(s4); s5 = simd_sum(s5); s6 = simd_sum(s6); s7 = simd_sum(s7);

                    const float m03 = metal::max(metal::max(s0, s1), metal::max(s2, s3));
                    const float m47 = metal::max(metal::max(s4, s5), metal::max(s6, s7));
                    const float next = metal::max(hi, metal::max(m03, m47));
                    const float keep = (denom > 0.0f) ? fast::exp(hi - next) : 0.0f;
                    const float p0 = fast::exp(s0 - next), p1 = fast::exp(s1 - next);
                    const float p2 = fast::exp(s2 - next), p3 = fast::exp(s3 - next);
                    const float p4 = fast::exp(s4 - next), p5 = fast::exp(s5 - next);
                    const float p6 = fast::exp(s6 - next), p7 = fast::exp(s7 - next);
                    denom = metal::fma(denom, keep, ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)));
                    hi = next;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        float acc = partial[d] * keep;
                        acc = metal::fma(p0, float(sh_v[0][d][lane]), acc);
                        acc = metal::fma(p1, float(sh_v[1][d][lane]), acc);
                        acc = metal::fma(p2, float(sh_v[2][d][lane]), acc);
                        acc = metal::fma(p3, float(sh_v[3][d][lane]), acc);
                        acc = metal::fma(p4, float(sh_v[4][d][lane]), acc);
                        acc = metal::fma(p5, float(sh_v[5][d][lane]), acc);
                        acc = metal::fma(p6, float(sh_v[6][d][lane]), acc);
                        acc = metal::fma(p7, float(sh_v[7][d][lane]), acc);
                        partial[d] = acc;
                    }}
                }} else {{
                    const int base_s = (blk0 >= 0) ? 0 : 4;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        const float qv = qr[d];
                        s0 = metal::fma(qv, float(sh_k[base_s + 0][d][lane]), s0);
                        s1 = metal::fma(qv, float(sh_k[base_s + 1][d][lane]), s1);
                        s2 = metal::fma(qv, float(sh_k[base_s + 2][d][lane]), s2);
                        s3 = metal::fma(qv, float(sh_k[base_s + 3][d][lane]), s3);
                    }}
                    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
                    const float next = metal::max(hi, metal::max(metal::max(s0, s1), metal::max(s2, s3)));
                    const float keep = (denom > 0.0f) ? fast::exp(hi - next) : 0.0f;
                    const float p0 = fast::exp(s0 - next), p1 = fast::exp(s1 - next);
                    const float p2 = fast::exp(s2 - next), p3 = fast::exp(s3 - next);
                    denom = metal::fma(denom, keep, (p0 + p1) + (p2 + p3));
                    hi = next;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        float acc = partial[d] * keep;
                        acc = metal::fma(p0, float(sh_v[base_s + 0][d][lane]), acc);
                        acc = metal::fma(p1, float(sh_v[base_s + 1][d][lane]), acc);
                        acc = metal::fma(p2, float(sh_v[base_s + 2][d][lane]), acc);
                        acc = metal::fma(p3, float(sh_v[base_s + 3][d][lane]), acc);
                        partial[d] = acc;
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            if (split_id == 0 && tail > 0) {{
                if (sg < tail) {{
                    const int key_idx = start + complete * 4 + sg;
                    {load_kv}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int r = 0; r < tail; ++r) {{
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        dot = metal::fma(qr[d], float(sh_k[r][d][lane]), dot);
                    }}
                    dot = simd_sum(dot);
                    const float next = metal::max(hi, dot);
                    const float keep = (denom > 0.0f) ? fast::exp(hi - next) : 0.0f;
                    const float add = fast::exp(dot - next);
                    denom = metal::fma(denom, keep, add);
                    hi = next;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        partial[d] = metal::fma(partial[d], keep, add * float(sh_v[r][d][lane]));
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }} else {{
            const int chunk_k = (n_valid + NUM_SPLITS - 1) / NUM_SPLITS;
            const int k_start = split_id * chunk_k;
            const int k_end = min(k_start + chunk_k, n_valid);
            for (int k0 = k_start; k0 < k_end; k0 += 8) {{
                const int rem = min(8, k_end - k0);
                if (sg < rem) {{
                    const int key_idx = start + k0 + sg;
                    {load_kv}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int r = 0; r < rem; ++r) {{
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        dot = metal::fma(qr[d], float(sh_k[r][d][lane]), dot);
                    }}
                    dot = simd_sum(dot);
                    const float next = metal::max(hi, dot);
                    const float keep = (denom > 0.0f) ? fast::exp(hi - next) : 0.0f;
                    const float add = fast::exp(dot - next);
                    denom = metal::fma(denom, keep, add);
                    hi = next;
                    #pragma unroll
                    for (int d = 0; d < E; ++d) {{
                        partial[d] = metal::fma(partial[d], keep, add * float(sh_v[r][d][lane]));
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}

        {epilogue}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_indexed_prefill_gqa8_q{bits}_g64_sk{int(splitk)}",
        input_names=["q", "kw", "ks", "kb", "vw", "vs", "vb", "slots", "ends", "padding", "blocks", "scale"],
        output_names=out_names,
        source=source,
    )


def indexed_prefill(
    q,
    k,
    v,
    slots,
    ends,
    padding,
    scale,
    selection=None,
    *,
    bits: int | None = None,
    use_quarot: bool = False,
    k_sink_bf16=None,
    v_sink_bf16=None,
    k_hot_bf16=None,
    v_hot_bf16=None,
    sink_lens=None,
    hot_starts=None,
    hot_ends=None,
):
    b, h, t, d = q.shape
    if b == 0 or t == 0:
        return mx.zeros((b, t, h * d), dtype=q.dtype)

    is_quant = isinstance(k, (tuple, list))
    if is_quant and not isinstance(v, (tuple, list)):
        raise TypeError("quantized indexed_prefill requires quantized tuple v bank")

    h_kv = int(k[0].shape[2]) if is_quant else int(k.shape[2])
    ratio = int(selection.ratio) if selection is not None else 1
    use_win = bool(
        is_quant
        and (
            (k_sink_bf16 is not None and v_sink_bf16 is not None and sink_lens is not None)
            or (
                k_hot_bf16 is not None
                and v_hot_bf16 is not None
                and hot_starts is not None
                and hot_ends is not None
            )
        )
    )
    can_gqa8 = (
        not use_win
        and d == 256
        and h_kv > 0
        and h % h_kv == 0
        and (h // h_kv) == 8
        and (selection is None or ratio == 4)
    )

    bt = b * t
    blocks = mx.array([0], dtype=mx.int32)
    topk = 1
    if selection is not None:
        raw_blocks = selection.blocks.astype(mx.int32)
        # Skip mx.sort on tiny B*T <= 8 (avoids ~18 us launch when Split-K dominates)
        do_sort = not (can_gqa8 and bt <= 8)
        blocks = mx.contiguous(mx.sort(raw_blocks, axis=-1) if do_sort else raw_blocks)
        topk = int(blocks.shape[-1])

    if can_gqa8:
        eff_splits = 16 if bt <= 8 else (4 if bt <= 16 else 1)
        if selection is not None and topk < eff_splits:
            eff_splits = 1
        use_splitk = eff_splits > 1

        eff_bits = (
            (4 if int(k[0].shape[3]) == 32 else 8) if bits is None else int(bits)
        ) if is_quant else 16
        q_in = get_hadamard_bank(256).transform(q, inverse=False) if (is_quant and use_quarot) else q
        q_c = mx.contiguous(q_in)
        slots_mx = mx.array(slots, dtype=mx.int32)
        ends_mx = mx.contiguous(ends.astype(mx.int32))
        pad_mx = mx.contiguous(padding.astype(mx.int32))
        scale_mx = mx.array([float(scale)], dtype=mx.float32)  # guard: allow-fp32

        inputs = (
            [q_c, k[0], k[1], k[2], v[0], v[1], v[2], slots_mx, ends_mx, pad_mx, blocks, scale_mx]
            if is_quant
            else [q_c, k, v, slots_mx, ends_mx, pad_mx, blocks, scale_mx]
        )
        kern = _gqa8_quant_kernel(eff_bits, use_splitk) if is_quant else _gqa8_bf16_kernel(use_splitk)
        tmpl = [
            ("T", q.dtype),
            ("SPARSE", selection is not None),
            ("TOPK", topk),
            ("KV_HEADS", h_kv),
            ("NUM_SPLITS", eff_splits),
        ]
        grid = (32, 8 * eff_splits, bt * h_kv)
        tg = (32, 8, 1)

        if use_splitk:
            rows = bt * h
            o_part, m_part, l_part = kern(  # guard: allow-fp32
                inputs=inputs,
                template=tmpl,
                grid=grid,
                threadgroup=tg,
                output_shapes=[(rows, eff_splits, d), (rows, eff_splits), (rows, eff_splits)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            red_tg_y = 8 if (rows % 8 == 0) else 1
            out = _splitk_reduce_kernel()(
                inputs=[o_part, m_part, l_part],
                template=[("T", q.dtype), ("NUM_SPLITS", eff_splits)],
                grid=(32, rows, 1),
                threadgroup=(32, red_tg_y, 1),
                output_shapes=[(b, t, h * d)],
                output_dtypes=[q.dtype],
            )[0]
        else:
            out = kern(
                inputs=inputs,
                template=tmpl,
                grid=grid,
                threadgroup=tg,
                output_shapes=[(b, t, h * d)],
                output_dtypes=[q.dtype],
            )[0]

        if is_quant and use_quarot:
            out = get_hadamard_bank(256).transform(out.reshape(b, t, h, d), inverse=True).reshape(b, t, h * d)
        return out

    # General fallback for non-(GQA=8, D=256, RATIO=4) shapes or quantized Sink+Hot BF16 window overlay
    if is_quant:
        eff_bits = (4 if int(k[0].shape[3]) == 32 else 8) if bits is None else int(bits)
        q_in = get_hadamard_bank(256).transform(q, inverse=False) if use_quarot else q
        inputs = [
            mx.contiguous(q_in),
            k[0],
            k[1],
            k[2],
            v[0],
            v[1],
            v[2],
            mx.array(slots, dtype=mx.int32),
            mx.contiguous(ends.astype(mx.int32)),
            mx.contiguous(padding.astype(mx.int32)),
            blocks,
            mx.array([float(scale)], dtype=mx.float32),  # guard: allow-fp32
        ]
        if use_win:
            h_kv = int(k[0].shape[2])
            dummy_w = mx.zeros((1, 1, h_kv, 256), dtype=q.dtype)
            zero_b = mx.zeros((b,), dtype=mx.int32)
            ks_w = mx.contiguous(k_sink_bf16) if (k_sink_bf16 is not None and int(k_sink_bf16.shape[1]) > 0) else dummy_w
            vs_w = mx.contiguous(v_sink_bf16) if (v_sink_bf16 is not None and int(v_sink_bf16.shape[1]) > 0) else dummy_w
            kh_w = mx.contiguous(k_hot_bf16) if (k_hot_bf16 is not None and int(k_hot_bf16.shape[1]) > 0) else dummy_w
            vh_w = mx.contiguous(v_hot_bf16) if (v_hot_bf16 is not None and int(v_hot_bf16.shape[1]) > 0) else dummy_w
            sl_i = sink_lens.astype(mx.int32) if (sink_lens is not None and k_sink_bf16 is not None and int(k_sink_bf16.shape[1]) > 0) else zero_b
            hs_i = hot_starts.astype(mx.int32) if (hot_starts is not None and k_hot_bf16 is not None and int(k_hot_bf16.shape[1]) > 0) else zero_b
            he_i = hot_ends.astype(mx.int32) if (hot_ends is not None and k_hot_bf16 is not None and int(k_hot_bf16.shape[1]) > 0) else zero_b
            inputs.extend([ks_w, vs_w, kh_w, vh_w, sl_i, hs_i, he_i])
        out = _quant_kernel(eff_bits, has_bf16_window=use_win)(
            inputs=inputs,
            template=[
                ("T", q.dtype),
                ("SPARSE", selection is not None),
                ("RATIO", ratio),
                ("TOPK", topk),
            ],
            grid=(1024, bt, h),
            threadgroup=(1024, 1, 1),
            output_shapes=[(b, t, h * d)],
            output_dtypes=[q.dtype],
        )[0]
        if use_quarot:
            out = get_hadamard_bank(256).transform(out.reshape(b, t, h, d), inverse=True).reshape(b, t, h * d)
        return out

    return _kernel()(
        inputs=[
            mx.contiguous(q),
            k,
            v,
            mx.array(slots, dtype=mx.int32),
            mx.contiguous(ends.astype(mx.int32)),
            mx.contiguous(padding.astype(mx.int32)),
            blocks,
            mx.array([float(scale)], dtype=mx.float32),  # guard: allow-fp32
        ],
        template=[
            ("T", q.dtype),
            ("SPARSE", selection is not None),
            ("RATIO", ratio),
            ("TOPK", topk),
        ],
        grid=(1024, bt, h),
        threadgroup=(1024, 1, 1),
        output_shapes=[(b, t, h * d)],
        output_dtypes=[q.dtype],
    )[0]
