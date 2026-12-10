"""Attention over slot-major KV banks without gathering a new bank per query.

Supports both uncompressed `BF16`/`FP16` banks and MLX affine quantized `Q8 g64` / `Q4-QuaRot g64`
banks (`fs-efa0`), unpacking directly inside SIMD registers (`8` elems/lane, `grp = lane >> 3`)
with FP32 online softmax accumulation. For `q4_quarot`, inverse `FWHT-64` runs on the output
immediately before returning so callers apply `sigmoid(gate)` strictly post-inverse-FWHT.

`fs-appn` adds a `GQA=8`, `D=256`, `RATIO=4` head-shared TG-staged fast path (`8` simdgroups =
`8` GQA query heads per `kv_head`, `8.0 KiB` TG SRAM `sh_k[8][8][32] + sh_v[8][8][32]`, `TILE_K=8`
2-block tiles with block-wise FP32 online softmax, zero cross-simdgroup transpose buffer, and
adaptive Split-K for small `B * T <= 16`).

`fs-nje0` / `fs-gty4` promotes a dedup-free `Q_TILE=1` GQA-8 `simdgroup_matrix<half,8,8>` (`TILE_K=16`,
`4` QSA blocks/tile) fast path for `B * T >= 16` (`BF16`/`FP16`, `Q8 g64`, `Q4-QuaRot g64`):
pinning `Q[8, 256]` in MMA fragments, loading/dequantizing `K^T`/`V` directly from L1-cached KV
banks into `thread_elements()` (using `uchar`/`uchar2` byte loads for `Q8`), reducing partial
scores in `1` TG barrier per `16` keys via double-buffered `Sw` (`2.0–4.0 KiB` TG SRAM), and
running FP32 online softmax (`fast::exp2`) in registers. `B * T < 16` stays on `fs-appn` Part A,
and non-`(GQA=8, D=256, RATIO=4)` shapes route cleanly to `_kernel` / `_quant_kernel`.
"""

from functools import lru_cache

import mlx.core as mx

from fast_shared.kv_quant import get_hadamard_bank

_GQA8_MMA_MIN_BT: int = 16
_GQA8_MMA_NSG_BY_BITS: dict[int, int] = {16: 4, 8: 4, 4: 2}
_GQA8_MMA_HEADER = """#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
inline const device uchar* _mma_as_u8(const device uint* p) { return reinterpret_cast<const device uchar*>(p); }
inline const constant uchar* _mma_as_u8(const constant uint* p) { return reinterpret_cast<const constant uchar*>(p); }
inline const device uchar2* _mma_as_u8x2(const device uint* p) { return reinterpret_cast<const device uchar2*>(p); }
inline const constant uchar2* _mma_as_u8x2(const constant uint* p) { return reinterpret_cast<const constant uchar2*>(p); }
inline const device uint2* _mma_as_u32x2(const device uint* p) { return reinterpret_cast<const device uint2*>(p); }
inline const constant uint2* _mma_as_u32x2(const constant uint* p) { return reinterpret_cast<const constant uint2*>(p); }
inline const device uint4* _mma_as_u32x4(const device uint* p) { return reinterpret_cast<const device uint4*>(p); }
inline const constant uint4* _mma_as_u32x4(const constant uint* p) { return reinterpret_cast<const constant uint4*>(p); }
template <typename T> inline const device vec<T, 2>* _mma_as_t2(const device T* p) { return reinterpret_cast<const device vec<T, 2>*>(p); }
template <typename T> inline const constant vec<T, 2>* _mma_as_t2(const constant T* p) { return reinterpret_cast<const constant vec<T, 2>*>(p); }
"""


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


def _mma_stride_decls(bits: int) -> str:
    if bits == 16:
        return """
        const int kv_heads = k_shape[2];
        const size_t slot_base = size_t(slots[b]) * size_t(k_shape[1]) * size_t(kv_heads) * 256u;
        """
    if bits == 8:
        return """
        const int kv_heads = kw_shape[2];
        const size_t w_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 64u;
        const size_t s_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 4u;
        auto kw_u8 = _mma_as_u8(kw + w_slot_base);
        auto vw_u8_2 = _mma_as_u8x2(vw + w_slot_base);
        """
    return """
        const int kv_heads = kw_shape[2];
        const size_t w_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 32u;
        const size_t s_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 4u;
        """


def _mma_qk_half(
    bits: int,
    n_tiles: int,
    d_sg: int,
    acc_name: str,
    blk_a: str,
    blk_b: str,
    *,
    is_dense: bool,
    dense_base: str,
    all_valid: bool,
) -> str:
    lines: list[str] = ["        {"]
    if not is_dense:
        lines.append(f"            const int my_blk = (my_col < 4) ? {blk_a} : {blk_b};")
        if all_valid:
            lines.append("            const int key0 = start + my_blk * 4 + (my_col & 3); const int key1 = key0 + 1;")
            v0_c, v1_c = "true", "true"
        else:
            lines.append("            const bool vp = (my_blk >= 0);")
            lines.append("            const int key0 = vp ? (start + my_blk * 4 + (my_col & 3)) : 0; const int key1 = vp ? (key0 + 1) : 0;")
            v0_c, v1_c = "vp", "vp"
    else:
        lines.append(f"            const int p0 = {dense_base} + my_col; const int p1 = p0 + 1;")
        if all_valid:
            lines.append("            const int key0 = start + p0; const int key1 = start + p1;")
            v0_c, v1_c = "true", "true"
        else:
            lines.append("            const bool v0 = (p0 < n_valid); const bool v1 = (p1 < n_valid);")
            lines.append("            const int key0 = v0 ? (start + p0) : 0; const int key1 = v1 ? (start + p1) : 0;")
            v0_c, v1_c = "v0", "v1"

    n_groups = d_sg // 64
    if bits == 16:
        lines.append(f"            const size_t kb0 = slot_base + (size_t(key0) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(sg * {d_sg} + my_row);")
        lines.append(f"            const size_t kb1 = slot_base + (size_t(key1) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(sg * {d_sg} + my_row);")
        lines.append("            simdgroup_half8x8 km;")
        for k in range(n_tiles):
            off = k * 8
            if all_valid:
                lines.append(f"            km.thread_elements()[0] = half(k[kb0 + {off}u]); km.thread_elements()[1] = half(k[kb1 + {off}u]);")
            else:
                lines.append(f"            km.thread_elements()[0] = {v0_c} ? half(k[kb0 + {off}u]) : half(0.0f); km.thread_elements()[1] = {v1_c} ? half(k[kb1 + {off}u]) : half(0.0f);")
            lines.append(f"            simdgroup_multiply_accumulate({acc_name}, q_{k}, km, {acc_name});")
    elif bits == 8:
        lines.append("            const size_t ti0 = size_t(key0) * size_t(kv_heads) + size_t(kh); const size_t ti1 = size_t(key1) * size_t(kv_heads) + size_t(kh);")
        lines.append(f"            const size_t wb0 = ti0 * 256u + size_t(sg * {d_sg} + my_row);")
        lines.append(f"            const size_t wb1 = ti1 * 256u + size_t(sg * {d_sg} + my_row);")
        lines.append("            simdgroup_half8x8 km;")
        for g in range(n_groups):
            g_off = f"size_t(sg * {n_groups} + {g})"
            lines.append("            {")
            if all_valid:
                lines.append(f"                const half ksc0 = half(ks[s_slot_base + ti0 * 4u + {g_off}]), kbi0 = half(kb[s_slot_base + ti0 * 4u + {g_off}]);")
                lines.append(f"                const half ksc1 = half(ks[s_slot_base + ti1 * 4u + {g_off}]), kbi1 = half(kb[s_slot_base + ti1 * 4u + {g_off}]);")
            else:
                lines.append(f"                const half ksc0 = {v0_c} ? half(ks[s_slot_base + ti0 * 4u + {g_off}]) : half(0.0f), kbi0 = {v0_c} ? half(kb[s_slot_base + ti0 * 4u + {g_off}]) : half(0.0f);")
                lines.append(f"                const half ksc1 = {v1_c} ? half(ks[s_slot_base + ti1 * 4u + {g_off}]) : half(0.0f), kbi1 = {v1_c} ? half(kb[s_slot_base + ti1 * 4u + {g_off}]) : half(0.0f);")
            for k in range(g * 8, g * 8 + 8):
                off = k * 8
                if all_valid:
                    lines.append(f"                km.thread_elements()[0] = metal::fma(half(kw_u8[wb0 + {off}u]), ksc0, kbi0); km.thread_elements()[1] = metal::fma(half(kw_u8[wb1 + {off}u]), ksc1, kbi1); simdgroup_multiply_accumulate({acc_name}, q_{k}, km, {acc_name});")
                else:
                    lines.append(f"                km.thread_elements()[0] = {v0_c} ? metal::fma(half(kw_u8[wb0 + {off}u]), ksc0, kbi0) : half(0.0f); km.thread_elements()[1] = {v1_c} ? metal::fma(half(kw_u8[wb1 + {off}u]), ksc1, kbi1) : half(0.0f); simdgroup_multiply_accumulate({acc_name}, q_{k}, km, {acc_name});")
            lines.append("            }")
    else:
        lines.append("            const size_t ti0 = size_t(key0) * size_t(kv_heads) + size_t(kh); const size_t ti1 = size_t(key1) * size_t(kv_heads) + size_t(kh);")
        lines.append(f"            const size_t wb0 = w_slot_base + ti0 * 32u + size_t(sg * {d_sg // 8});")
        lines.append(f"            const size_t wb1 = w_slot_base + ti1 * 32u + size_t(sg * {d_sg // 8});")
        lines.append("            const uint nsh = uint(my_row) * 4u;")
        lines.append("            simdgroup_half8x8 km;")
        for g in range(n_groups):
            g_off = f"size_t(sg * {n_groups} + {g})"
            lines.append("            {")
            if all_valid:
                lines.append(f"                const half ksc0 = half(ks[s_slot_base + ti0 * 4u + {g_off}]), kbi0 = half(kb[s_slot_base + ti0 * 4u + {g_off}]);")
                lines.append(f"                const half ksc1 = half(ks[s_slot_base + ti1 * 4u + {g_off}]), kbi1 = half(kb[s_slot_base + ti1 * 4u + {g_off}]);")
            else:
                lines.append(f"                const half ksc0 = {v0_c} ? half(ks[s_slot_base + ti0 * 4u + {g_off}]) : half(0.0f), kbi0 = {v0_c} ? half(kb[s_slot_base + ti0 * 4u + {g_off}]) : half(0.0f);")
                lines.append(f"                const half ksc1 = {v1_c} ? half(ks[s_slot_base + ti1 * 4u + {g_off}]) : half(0.0f), kbi1 = {v1_c} ? half(kb[s_slot_base + ti1 * 4u + {g_off}]) : half(0.0f);")
            for k in range(g * 8, g * 8 + 8):
                if all_valid:
                    lines.append(f"                {{ const uint w0 = kw[wb0 + {k}u], w1 = kw[wb1 + {k}u]; km.thread_elements()[0] = metal::fma(half((w0 >> nsh) & 0xFu), ksc0, kbi0); km.thread_elements()[1] = metal::fma(half((w1 >> nsh) & 0xFu), ksc1, kbi1); simdgroup_multiply_accumulate({acc_name}, q_{k}, km, {acc_name}); }}")
                else:
                    lines.append(f"                {{ const uint w0 = {v0_c} ? kw[wb0 + {k}u] : 0u, w1 = {v1_c} ? kw[wb1 + {k}u] : 0u; km.thread_elements()[0] = {v0_c} ? metal::fma(half((w0 >> nsh) & 0xFu), ksc0, kbi0) : half(0.0f); km.thread_elements()[1] = {v1_c} ? metal::fma(half((w1 >> nsh) & 0xFu), ksc1, kbi1) : half(0.0f); simdgroup_multiply_accumulate({acc_name}, q_{k}, km, {acc_name}); }}")
            lines.append("            }")
    lines.append("        }")
    return "\n".join(lines)


def _gqa8_mma_b4_sg2_source() -> str:
    """Zero-spill (`0 B` on Apple9 & Apple10), `6224 B` TG SRAM `Q4` 2-SG GQA-8 MMA source.

    Stages `Q` (`Qs[2][16][32]`) and uniform per-TG metadata (`tg_u[12]`, `tg_blk[2][4]`) in
    threadgroup SRAM so all 16 FP32 output accumulators (`o_0..o_15`, 32 GPRs) stay live under
    Apple9's 64-GPR (`maxTotalThreadsPerThreadgroup == 1024`) cliff while Q@K^T runs a `g`-outer
    interleaved 2-accumulator (`s_acc_0`, `s_acc_1`) loop with 64-bit `uint2` K loads and 128-bit
    `uint4` V loads (1× Qs read per tile, 2× MMA ILP, zero extra cross-SG barriers).
    """
    o_decls = "\n".join(
        f"        simdgroup_float8x8 o_{k} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
        for k in range(16)
    )
    o_scale = "\n".join(
        f"            o_{k}.thread_elements()[0] *= keep; o_{k}.thread_elements()[1] *= keep;"
        for k in range(16)
    )
    epi_stores = "\n".join(
        f"        out[obase + {k * 8}u] = T(o_{k}.thread_elements()[0] * inv_l); "
        f"out[obase + {k * 8 + 1}u] = T(o_{k}.thread_elements()[1] * inv_l);"
        for k in range(16)
    )
    q_init = "\n".join(
        [
            "        {",
            "            auto q2 = _mma_as_t2(q);",
            "            const size_t q2b = (((size_t(qt / q_shape[2]) * size_t(q_shape[1]) + size_t(kh * 8 + my_row)) * size_t(q_shape[2]) + size_t(qt % q_shape[2])) * 256u + size_t(sg * 128 + my_col)) >> 1;",
        ]
        + [f"            Qs[sg][{k}][lane] = half2(q2[q2b + {k * 4}u]);" for k in range(16)]
        + [
            "        }",
            "        simdgroup_barrier(mem_flags::mem_threadgroup);",
        ]
    )

    def _tile_step(is_sparse: bool) -> str:
        if is_sparse:
            mbh0 = "simd_shuffle(_bl, ushort((my_col < 4) ? 0 : 1))"
            mbh1 = "simd_shuffle(_bl, ushort((my_col < 4) ? 2 : 3))"
            mbv0 = "simd_shuffle(_bl, ushort((my_row < 4) ? 0 : 1))"
            mbv1 = "simd_shuffle(_bl, ushort((my_row < 4) ? 2 : 3))"
        else:
            mbh0, mbh1 = "bi + ((my_col < 4) ? 0 : 1)", "bi + 2 + ((my_col < 4) ? 0 : 1)"
            mbv0, mbv1 = "bi + ((my_row < 4) ? 0 : 1)", "bi + 2 + ((my_row < 4) ? 0 : 1)"

        qk = [
            "            {",
            "                simdgroup_float8x8 s_acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);",
            "                simdgroup_float8x8 s_acc_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);",
            "                const uint _kvh = tg_u[2];",
            "                const int _st = int(tg_u[3]), _kh = int(tg_u[1]);",
            "                const size_t _wsb = size_t(tg_u[4]) | (size_t(tg_u[5]) << 32);",
            f"                const uint ti0_0 = uint((_st + ({mbh0}) * 4 + (my_col & 3)) * int(_kvh) + _kh);",
            f"                const uint ti0_1 = uint((_st + ({mbh1}) * 4 + (my_col & 3)) * int(_kvh) + _kh);",
            "                const uint nsh = uint(my_row) * 4u;",
            "                simdgroup_half8x8 km, qm;",
            "                auto kw2 = _mma_as_u32x2(kw);",
            "                #pragma clang loop unroll(disable)",
            "                for (int g = 0; g < 2; ++g) {",
            "                    const uint go = uint(sg * 2 + g);",
            "                    const half ksc0_0 = half(ks[(_wsb >> 3) + size_t(ti0_0 * 4u + go)]), kbi0_0 = half(kb[(_wsb >> 3) + size_t(ti0_0 * 4u + go)]);",
            "                    const half ksc1_0 = half(ks[(_wsb >> 3) + size_t((ti0_0 + _kvh) * 4u + go)]), kbi1_0 = half(kb[(_wsb >> 3) + size_t((ti0_0 + _kvh) * 4u + go)]);",
            "                    const half ksc0_1 = half(ks[(_wsb >> 3) + size_t(ti0_1 * 4u + go)]), kbi0_1 = half(kb[(_wsb >> 3) + size_t(ti0_1 * 4u + go)]);",
            "                    const half ksc1_1 = half(ks[(_wsb >> 3) + size_t((ti0_1 + _kvh) * 4u + go)]), kbi1_1 = half(kb[(_wsb >> 3) + size_t((ti0_1 + _kvh) * 4u + go)]);",
            "                    #pragma unroll",
            "                    for (uint j = 0u; j < 4u; ++j) {",
            "                        const uint q2i = uint(g * 4) + j;",
            "                        const uint2 w00 = kw2[(_wsb >> 1) + size_t(ti0_0 * 16u + uint(sg * 8) + q2i)];",
            "                        const uint2 w10 = kw2[(_wsb >> 1) + size_t((ti0_0 + _kvh) * 16u + uint(sg * 8) + q2i)];",
            "                        const uint2 w01 = kw2[(_wsb >> 1) + size_t(ti0_1 * 16u + uint(sg * 8) + q2i)];",
            "                        const uint2 w11 = kw2[(_wsb >> 1) + size_t((ti0_1 + _kvh) * 16u + uint(sg * 8) + q2i)];",
        ]
        for ci, comp in enumerate(("x", "y")):
            qk += [
                f"                        {{ const half2 _qv = Qs[sg][q2i * 2u + {ci}u][lane]; qm.thread_elements()[0] = _qv.x; qm.thread_elements()[1] = _qv.y;",
                f"                          km.thread_elements()[0] = metal::fma(half((w00.{comp} >> nsh) & 0xFu), ksc0_0, kbi0_0);",
                f"                          km.thread_elements()[1] = metal::fma(half((w10.{comp} >> nsh) & 0xFu), ksc1_0, kbi1_0);",
                "                          simdgroup_multiply_accumulate(s_acc_0, qm, km, s_acc_0);",
                f"                          km.thread_elements()[0] = metal::fma(half((w01.{comp} >> nsh) & 0xFu), ksc0_1, kbi0_1);",
                f"                          km.thread_elements()[1] = metal::fma(half((w11.{comp} >> nsh) & 0xFu), ksc1_1, kbi1_1);",
                "                          simdgroup_multiply_accumulate(s_acc_1, qm, km, s_acc_1); }",
            ]
        qk += [
            "                    }",
            "                }",
            "                Sw[buf][sg][0][lane] = s_acc_0.thread_elements()[0];",
            "                Sw[buf][sg][1][lane] = s_acc_0.thread_elements()[1];",
            "                Sw[buf][sg][2][lane] = s_acc_1.thread_elements()[0];",
            "                Sw[buf][sg][3][lane] = s_acc_1.thread_elements()[1];",
            "            }",
        ]

        def _pv_h(mbv: str, ph_e: str) -> str:
            pl = [
                "            {",
                f"                simdgroup_half8x8 p_mat; p_mat.thread_elements()[0] = {ph_e}.x; p_mat.thread_elements()[1] = {ph_e}.y;",
                "                const uint _kvh = tg_u[2];",
                "                const size_t _wsb = size_t(tg_u[4]) | (size_t(tg_u[5]) << 32);",
                f"                const uint ti = uint((int(tg_u[3]) + ({mbv}) * 4 + (my_row & 3)) * int(_kvh) + int(tg_u[1]));",
                "                const uint nsh0 = uint(my_col) * 4u;",
                "                simdgroup_half8x8 vm;",
                "                auto vw4 = _mma_as_u32x4(vw);",
                "                const size_t wb4 = (_wsb >> 2) + size_t(ti) * 8u + size_t(sg * 4);",
            ]
            for g in range(2):
                pl.append("                {")
                pl.append(
                    f"                    const half vsc = half(vs[(_wsb >> 3) + size_t(ti) * 4u + size_t(sg * 2 + {g})]), "
                    f"vbi = half(vb[(_wsb >> 3) + size_t(ti) * 4u + size_t(sg * 2 + {g})]);"
                )
                for j in range(2):
                    pl.append(f"                    {{ const uint4 v4 = vw4[wb4 + {g * 2 + j}u];")
                    for ci, comp in enumerate(("x", "y", "z", "w")):
                        k = g * 8 + j * 4 + ci
                        pl.append(
                            f"                      {{ const uint sh = v4.{comp} >> nsh0; "
                            f"vm.thread_elements()[0] = metal::fma(half(sh & 0xFu), vsc, vbi); "
                            f"vm.thread_elements()[1] = metal::fma(half((sh >> 4) & 0xFu), vsc, vbi); "
                            f"simdgroup_multiply_accumulate(o_{k}, p_mat, vm, o_{k}); }}"
                        )
                    pl.append("                    }")
                pl.append("                }")
            pl.append("            }")
            return "\n".join(pl)

        pv_code = _pv_h(mbv0, "ph_0") + "\n" + _pv_h(mbv1, "ph_1")
        return f"""{chr(10).join(qk)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float _scl = as_type<float>(tg_u[11]);
            float sc_0 = (Sw[buf][0][0][lane] + Sw[buf][1][0][lane]) * _scl;
            float sc_1 = (Sw[buf][0][1][lane] + Sw[buf][1][1][lane]) * _scl;
            float sc_2 = (Sw[buf][0][2][lane] + Sw[buf][1][2][lane]) * _scl;
            float sc_3 = (Sw[buf][0][3][lane] + Sw[buf][1][3][lane]) * _scl;
            buf ^= 1;
            float tile_m = metal::max(metal::max(sc_0, sc_1), metal::max(sc_2, sc_3));
            tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(1)));
            tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(8)));
            const float next_m = metal::max(row_m, tile_m);
            const float keep = (row_l > 0.0f && next_m > -INFINITY) ? fast::exp2(row_m - next_m) : 0.0f;
            const float pv_0 = (sc_0 > -INFINITY) ? fast::exp2(sc_0 - next_m) : 0.0f;
            const float pv_1 = (sc_1 > -INFINITY) ? fast::exp2(sc_1 - next_m) : 0.0f;
            const float pv_2 = (sc_2 > -INFINITY) ? fast::exp2(sc_2 - next_m) : 0.0f;
            const float pv_3 = (sc_3 > -INFINITY) ? fast::exp2(sc_3 - next_m) : 0.0f;
            float l_add = (pv_0 + pv_1) + (pv_2 + pv_3);
            l_add += simd_shuffle_xor(l_add, ushort(1));
            l_add += simd_shuffle_xor(l_add, ushort(8));
            row_l = metal::fma(row_l, keep, l_add); row_m = next_m;
            const half2 ph_0 = half2(half(pv_0), half(pv_1));
            const half2 ph_1 = half2(half(pv_2), half(pv_3));
{o_scale}
{pv_code}"""

    mpv_lines: list[str] = []
    for g in range(2):
        mpv_lines.append("                {")
        mpv_lines.append(
            f"                    const half vsc = vv ? half(vs[(_wsb >> 3) + size_t(ti) * 4u + size_t(sg * 2 + {g})]) : half(0.0f), "
            f"vbi = vv ? half(vb[(_wsb >> 3) + size_t(ti) * 4u + size_t(sg * 2 + {g})]) : half(0.0f);"
        )
        for k in range(g * 8, g * 8 + 8):
            mpv_lines.append(
                f"                    {{ const uint sh = (vv ? vw[_wsb + size_t(ti) * 32u + size_t(sg * 16 + {k})] : 0u) >> nsh0; "
                f"vm.thread_elements()[0] = vv ? metal::fma(half(sh & 0xFu), vsc, vbi) : half(0.0f); "
                f"vm.thread_elements()[1] = vv ? metal::fma(half((sh >> 4) & 0xFu), vsc, vbi) : half(0.0f); "
                f"simdgroup_multiply_accumulate(o_{k}, p_mat, vm, o_{k}); }}"
            )
        mpv_lines.append("                }")

    return f"""
        constexpr float LOG2E = 1.44269504088896340736f;
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        threadgroup float Sw[2][2][4][32];
        threadgroup half2 Qs[2][16][32];
        threadgroup uint tg_u[12];
        if (sg == 0 && lane == 0) {{
            const int qtkh = int(threadgroup_position_in_grid.z);
            const int qt = qtkh / KV_HEADS;
            const int kh = qtkh % KV_HEADS;
            const int kvh = kw_shape[2];
            const int b = qt / q_shape[2];
            const int st = padding[b];
            const size_t wsb = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kvh) * 32u;
            const size_t br = size_t(qt) * size_t(TOPK);
            const int nv = max(0, ends[qt] - st);
            const bool us = (SPARSE && (nv / 4) > TOPK);
            tg_u[0] = uint(qt); tg_u[1] = uint(kh); tg_u[2] = uint(kvh); tg_u[3] = uint(st);
            tg_u[4] = uint(wsb & 0xFFFFFFFFu); tg_u[5] = uint(wsb >> 32);
            tg_u[6] = uint(us ? TOPK : ((nv / 4) & ~3));
            tg_u[7] = us ? 1u : 0u;
            tg_u[8] = 0u;
            tg_u[9] = uint(br & 0xFFFFFFFFu); tg_u[10] = uint(br >> 32);
            tg_u[11] = as_type<uint>(scale[0] * LOG2E);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int qt = int(tg_u[0]), kh = int(tg_u[1]);
        const int qid = lane >> 2;
        const int my_row = (qid & 4) + ((lane >> 1) & 3);
        const int my_col = ((qid & 2) << 1) + ((lane & 1) << 1);
{q_init}
{o_decls}
        float row_m = -INFINITY;
        float row_l = 0.0f;
        int buf = 0;
        if (tg_u[7]) {{
            for (int bi = 0; bi < TOPK; bi += 4) {{
                const size_t _br_s = size_t(tg_u[9]) | (size_t(tg_u[10]) << 32);
                const int _bl = (bi + (lane & 3) < TOPK) ? blocks[_br_s + size_t(bi + (lane & 3))] : -1;
                if (!simd_all(_bl >= 0)) {{
                    if (sg == 0 && lane == 0) tg_u[8] = 1u;
                    continue;
                }}
{_tile_step(True)}
            }}
        }} else {{
            const int n_blocks = int(tg_u[6]);
            for (int bi = 0; bi < n_blocks; bi += 4) {{
{_tile_step(False)}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int n_valid2 = max(0, ends[int(tg_u[0])] - int(tg_u[3]));
        const int complete2 = n_valid2 / 4;
        const int tail_start = tg_u[7] ? (complete2 * 4) : ((complete2 & ~3) * 4);
        const int n_sm_iters = tg_u[8] ? ((TOPK + 1) / 2) : 0;
        const int n_dt_iters = (n_valid2 > tail_start) ? ((n_valid2 - tail_start + 7) / 8) : 0;
        const int n_m_iters = n_sm_iters + n_dt_iters;
        for (int mi = 0; mi < n_m_iters; ++mi) {{
            const bool m_is_dense = (mi >= n_sm_iters);
            const size_t _br = size_t(tg_u[9]) | (size_t(tg_u[10]) << 32);
            int mblk_a = -1, mblk_b = -1, m_base = 0;
            if (m_is_dense) {{
                m_base = tail_start + (mi - n_sm_iters) * 8;
            }} else {{
                const int b4 = (mi >> 1) * 4;
                const bool all_pos = (b4 + 3 < TOPK)
                    && (blocks[_br + size_t(b4)] >= 0)
                    && (blocks[_br + size_t(b4 + 1)] >= 0)
                    && (blocks[_br + size_t(b4 + 2)] >= 0)
                    && (blocks[_br + size_t(b4 + 3)] >= 0);
                if (all_pos) continue;
                const int idx0 = mi * 2;
                mblk_a = (idx0 < TOPK) ? blocks[_br + size_t(idx0)] : -1;
                mblk_b = (idx0 + 1 < TOPK) ? blocks[_br + size_t(idx0 + 1)] : -1;
                if (mblk_a < 0 && mblk_b < 0) continue;
            }}
            simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            {{
                const int _st = int(tg_u[3]); const uint _kvh = tg_u[2];
                const size_t _wsb = size_t(tg_u[4]) | (size_t(tg_u[5]) << 32);
                const int _kh = int(tg_u[1]);
                const int mb_k = (my_col < 4) ? mblk_a : mblk_b;
                const int p0 = m_base + my_col; const int p1 = p0 + 1;
                const bool v0 = m_is_dense ? (p0 < n_valid2) : (mb_k >= 0);
                const bool v1 = m_is_dense ? (p1 < n_valid2) : (mb_k >= 0);
                const int key0 = v0 ? (_st + (m_is_dense ? p0 : (mb_k * 4 + (my_col & 3)))) : 0;
                const int key1 = v1 ? (_st + (m_is_dense ? p1 : (mb_k * 4 + (my_col & 3) + 1))) : 0;
                const uint ti0 = uint(key0 * int(_kvh) + _kh), ti1 = uint(key1 * int(_kvh) + _kh);
                const uint nsh = uint(my_row) * 4u;
                simdgroup_half8x8 km, qm;
                #pragma clang loop unroll(disable)
                for (int g = 0; g < 2; ++g) {{
                    const uint go = uint(sg * 2 + g);
                    const half ksc0 = v0 ? half(ks[(_wsb >> 3) + size_t(ti0 * 4u + go)]) : half(0.0f), kbi0 = v0 ? half(kb[(_wsb >> 3) + size_t(ti0 * 4u + go)]) : half(0.0f);
                    const half ksc1 = v1 ? half(ks[(_wsb >> 3) + size_t(ti1 * 4u + go)]) : half(0.0f), kbi1 = v1 ? half(kb[(_wsb >> 3) + size_t(ti1 * 4u + go)]) : half(0.0f);
                    #pragma unroll
                    for (uint kk = 0u; kk < 8u; ++kk) {{
                        const uint ki = uint(g * 8) + kk;
                        const half2 _qv = Qs[sg][ki][lane]; qm.thread_elements()[0] = _qv.x; qm.thread_elements()[1] = _qv.y;
                        const uint w0 = v0 ? kw[_wsb + size_t(ti0) * 32u + size_t(sg * 16) + ki] : 0u;
                        const uint w1 = v1 ? kw[_wsb + size_t(ti1) * 32u + size_t(sg * 16) + ki] : 0u;
                        km.thread_elements()[0] = v0 ? metal::fma(half((w0 >> nsh) & 0xFu), ksc0, kbi0) : half(0.0f);
                        km.thread_elements()[1] = v1 ? metal::fma(half((w1 >> nsh) & 0xFu), ksc1, kbi1) : half(0.0f);
                        simdgroup_multiply_accumulate(s_acc, qm, km, s_acc);
                    }}
                }}
            }}
            Sw[buf][sg][0][lane] = s_acc.thread_elements()[0]; Sw[buf][sg][1][lane] = s_acc.thread_elements()[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float _scl = as_type<float>(tg_u[11]);
            float sc_0 = (Sw[buf][0][0][lane] + Sw[buf][1][0][lane]) * _scl;
            float sc_1 = (Sw[buf][0][1][lane] + Sw[buf][1][1][lane]) * _scl;
            buf ^= 1;
            if (m_is_dense) {{
                if ((m_base + my_col) >= n_valid2) sc_0 = -INFINITY;
                if ((m_base + my_col + 1) >= n_valid2) sc_1 = -INFINITY;
            }} else {{
                if (((my_col < 4) ? mblk_a : mblk_b) < 0) {{ sc_0 = -INFINITY; sc_1 = -INFINITY; }}
            }}
            float tile_m = metal::max(sc_0, sc_1);
            tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(1)));
            tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(8)));
            const float next_m = metal::max(row_m, tile_m);
            const float keep = (row_l > 0.0f && next_m > -INFINITY) ? fast::exp2(row_m - next_m) : 0.0f;
            const float pv_0 = (sc_0 > -INFINITY) ? fast::exp2(sc_0 - next_m) : 0.0f;
            const float pv_1 = (sc_1 > -INFINITY) ? fast::exp2(sc_1 - next_m) : 0.0f;
            float l_add = pv_0 + pv_1;
            l_add += simd_shuffle_xor(l_add, ushort(1));
            l_add += simd_shuffle_xor(l_add, ushort(8));
            row_l = metal::fma(row_l, keep, l_add); row_m = next_m;
            const half2 ph_0 = half2(half(pv_0), half(pv_1));
{o_scale}
            {{
                const int _st = int(tg_u[3]); const uint _kvh = tg_u[2];
                const size_t _wsb = size_t(tg_u[4]) | (size_t(tg_u[5]) << 32);
                const int _kh = int(tg_u[1]);
                simdgroup_half8x8 p_mat; p_mat.thread_elements()[0] = ph_0.x; p_mat.thread_elements()[1] = ph_0.y;
                const int mb_v = (my_row < 4) ? mblk_a : mblk_b;
                const int pv = m_base + my_row;
                const bool vv = m_is_dense ? (pv < n_valid2) : (mb_v >= 0);
                const int kv = vv ? (_st + (m_is_dense ? pv : (mb_v * 4 + (my_row & 3)))) : 0;
                const uint ti = uint(kv * int(_kvh) + _kh);
                const uint nsh0 = uint(my_col) * 4u;
                simdgroup_half8x8 vm;
{chr(10).join(mpv_lines)}
            }}
        }}
        const float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
        const size_t obase = (size_t(tg_u[0]) * size_t(q_shape[1]) + size_t(int(tg_u[1]) * 8 + my_row)) * 256u + size_t(sg * 128 + my_col);
{epi_stores}
    """


def _gqa8_mma_sg2_source(bits: int) -> str:
    """Zero-spill (`0 B`) 2-SG GQA-8 MMA source (specializes `bits == 4` with `Qs` + `uint2/uint4` ILP2)."""
    if bits == 4:
        return _gqa8_mma_b4_sg2_source()
    d_sg = 128
    n_tiles = 16
    n_groups = 2

    if bits == 16:
        stride_decl = """        const int kv_heads = k_shape[2];
        const size_t slot_base = size_t(slots[qt / q_shape[2]]) * size_t(k_shape[1]) * size_t(kv_heads) * 256u;"""
        fast_qk_body = """                const uint d_off = uint(sg * 128 + my_row);
                simdgroup_half8x8 km, qm;
                #pragma clang loop unroll_count(2)
                for (uint ki = 0u; ki < 16u; ++ki) {
                    const uint off = ki * 8u;
                    const size_t qo = qbase + size_t(off); qm.thread_elements()[0] = half(q[qo]); qm.thread_elements()[1] = half(q[qo + 1u]);
                    km.thread_elements()[0] = half(k[slot_base + size_t(ti0_0 * 256u + d_off + off)]);
                    km.thread_elements()[1] = half(k[slot_base + size_t((ti0_0 + uint(kv_heads)) * 256u + d_off + off)]);
                    simdgroup_multiply_accumulate(s_acc_0, qm, km, s_acc_0);
                    km.thread_elements()[0] = half(k[slot_base + size_t(ti0_1 * 256u + d_off + off)]);
                    km.thread_elements()[1] = half(k[slot_base + size_t((ti0_1 + uint(kv_heads)) * 256u + d_off + off)]);
                    simdgroup_multiply_accumulate(s_acc_1, qm, km, s_acc_1);
                }"""
        masked_qk_body = """                const uint d_off = uint(sg * 128 + my_row);
                simdgroup_half8x8 km, qm;
                #pragma clang loop unroll(disable)
                for (uint ki = 0u; ki < 16u; ++ki) {
                    const uint off = ki * 8u;
                    const size_t qo = qbase + size_t(off); qm.thread_elements()[0] = half(q[qo]); qm.thread_elements()[1] = half(q[qo + 1u]);
                    km.thread_elements()[0] = v0 ? half(k[slot_base + size_t(ti0 * 256u + d_off + off)]) : half(0.0f);
                    km.thread_elements()[1] = v1 ? half(k[slot_base + size_t(ti1 * 256u + d_off + off)]) : half(0.0f);
                    simdgroup_multiply_accumulate(s_acc, qm, km, s_acc);
                }"""
        fast_pv_body = "\n".join(
            [
                "                const size_t vb_off = slot_base + ti * 256u + size_t(sg * 128 + my_col);",
                "                simdgroup_half8x8 vm;",
            ]
            + [
                f"                vm.thread_elements()[0] = half(v[vb_off + {k * 8}u]); vm.thread_elements()[1] = half(v[vb_off + {k * 8 + 1}u]); simdgroup_multiply_accumulate(o_{k}, p_mat, vm, o_{k});"
                for k in range(n_tiles)
            ]
        )
        masked_pv_body = "\n".join(
            [
                "                const size_t vb_off = slot_base + ti * 256u + size_t(sg * 128 + my_col);",
                "                simdgroup_half8x8 vm;",
            ]
            + [
                f"                vm.thread_elements()[0] = vv ? half(v[vb_off + {k * 8}u]) : half(0.0f); vm.thread_elements()[1] = vv ? half(v[vb_off + {k * 8 + 1}u]) : half(0.0f); simdgroup_multiply_accumulate(o_{k}, p_mat, vm, o_{k});"
                for k in range(n_tiles)
            ]
        )
    elif bits == 8:
        stride_decl = """        const int kv_heads = kw_shape[2];
        const size_t w_slot_base = size_t(slots[qt / q_shape[2]]) * size_t(kw_shape[1]) * size_t(kv_heads) * 64u;
        auto kw_u8 = _mma_as_u8(kw + w_slot_base);
        auto vw_u8_2 = _mma_as_u8x2(vw + w_slot_base);"""
        fast_qk_body = """                const uint d_off = uint(sg * 128 + my_row);
                simdgroup_half8x8 km, qm;
                #pragma clang loop unroll(disable)
                for (int g = 0; g < 2; ++g) {
                    const uint go = uint(sg * 2 + g);
                    const half ksc0_0 = half(ks[(w_slot_base >> 4) + size_t(ti0_0 * 4u + go)]), kbi0_0 = half(kb[(w_slot_base >> 4) + size_t(ti0_0 * 4u + go)]);
                    const half ksc1_0 = half(ks[(w_slot_base >> 4) + size_t((ti0_0 + uint(kv_heads)) * 4u + go)]), kbi1_0 = half(kb[(w_slot_base >> 4) + size_t((ti0_0 + uint(kv_heads)) * 4u + go)]);
                    const half ksc0_1 = half(ks[(w_slot_base >> 4) + size_t(ti0_1 * 4u + go)]), kbi0_1 = half(kb[(w_slot_base >> 4) + size_t(ti0_1 * 4u + go)]);
                    const half ksc1_1 = half(ks[(w_slot_base >> 4) + size_t((ti0_1 + uint(kv_heads)) * 4u + go)]), kbi1_1 = half(kb[(w_slot_base >> 4) + size_t((ti0_1 + uint(kv_heads)) * 4u + go)]);
                    #pragma clang loop unroll(disable)
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint ki = uint(g * 8 + kk); const uint off = ki * 8u;
                        const size_t qo = qbase + size_t(off); qm.thread_elements()[0] = half(q[qo]); qm.thread_elements()[1] = half(q[qo + 1u]);
                        km.thread_elements()[0] = metal::fma(half(kw_u8[size_t(ti0_0 * 256u + d_off + off)]), ksc0_0, kbi0_0);
                        km.thread_elements()[1] = metal::fma(half(kw_u8[size_t((ti0_0 + uint(kv_heads)) * 256u + d_off + off)]), ksc1_0, kbi1_0);
                        simdgroup_multiply_accumulate(s_acc_0, qm, km, s_acc_0);
                        km.thread_elements()[0] = metal::fma(half(kw_u8[size_t(ti0_1 * 256u + d_off + off)]), ksc0_1, kbi0_1);
                        km.thread_elements()[1] = metal::fma(half(kw_u8[size_t((ti0_1 + uint(kv_heads)) * 256u + d_off + off)]), ksc1_1, kbi1_1);
                        simdgroup_multiply_accumulate(s_acc_1, qm, km, s_acc_1);
                    }
                }"""
        masked_qk_body = """                const uint d_off = uint(sg * 128 + my_row);
                simdgroup_half8x8 km, qm;
                #pragma clang loop unroll(disable)
                for (int g = 0; g < 2; ++g) {
                    const uint go = uint(sg * 2 + g);
                    const half ksc0 = v0 ? half(ks[(w_slot_base >> 4) + size_t(ti0 * 4u + go)]) : half(0.0f), kbi0 = v0 ? half(kb[(w_slot_base >> 4) + size_t(ti0 * 4u + go)]) : half(0.0f);
                    const half ksc1 = v1 ? half(ks[(w_slot_base >> 4) + size_t(ti1 * 4u + go)]) : half(0.0f), kbi1 = v1 ? half(kb[(w_slot_base >> 4) + size_t(ti1 * 4u + go)]) : half(0.0f);
                    #pragma clang loop unroll(disable)
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint ki = uint(g * 8 + kk); const uint off = ki * 8u;
                        const size_t qo = qbase + size_t(off); qm.thread_elements()[0] = half(q[qo]); qm.thread_elements()[1] = half(q[qo + 1u]);
                        km.thread_elements()[0] = v0 ? metal::fma(half(kw_u8[size_t(ti0 * 256u + d_off + off)]), ksc0, kbi0) : half(0.0f);
                        km.thread_elements()[1] = v1 ? metal::fma(half(kw_u8[size_t(ti1 * 256u + d_off + off)]), ksc1, kbi1) : half(0.0f);
                        simdgroup_multiply_accumulate(s_acc, qm, km, s_acc);
                    }
                }"""
        fast_pv_lines = [
            "                const size_t wb = ti * 128u + size_t(sg * 64 + (my_col >> 1));",
            "                simdgroup_half8x8 vm;",
        ]
        masked_pv_lines = list(fast_pv_lines)
        for g in range(n_groups):
            fast_pv_lines.append("                {")
            fast_pv_lines.append(f"                    const half vsc = half(vs[(w_slot_base >> 4) + ti * 4u + size_t(sg * 2 + {g})]), vbi = half(vb[(w_slot_base >> 4) + ti * 4u + size_t(sg * 2 + {g})]);")
            masked_pv_lines.append("                {")
            masked_pv_lines.append(f"                    const half vsc = vv ? half(vs[(w_slot_base >> 4) + ti * 4u + size_t(sg * 2 + {g})]) : half(0.0f), vbi = vv ? half(vb[(w_slot_base >> 4) + ti * 4u + size_t(sg * 2 + {g})]) : half(0.0f);")
            for k in range(g * 8, g * 8 + 8):
                off2 = k * 4
                fast_pv_lines.append(f"                    {{ const uchar2 v2 = vw_u8_2[wb + {off2}u]; vm.thread_elements()[0] = metal::fma(half(v2.x), vsc, vbi); vm.thread_elements()[1] = metal::fma(half(v2.y), vsc, vbi); simdgroup_multiply_accumulate(o_{k}, p_mat, vm, o_{k}); }}")
                masked_pv_lines.append(f"                    {{ const uchar2 v2 = vv ? vw_u8_2[wb + {off2}u] : uchar2(0); vm.thread_elements()[0] = vv ? metal::fma(half(v2.x), vsc, vbi) : half(0.0f); vm.thread_elements()[1] = vv ? metal::fma(half(v2.y), vsc, vbi) : half(0.0f); simdgroup_multiply_accumulate(o_{k}, p_mat, vm, o_{k}); }}")
            fast_pv_lines.append("                }")
            masked_pv_lines.append("                }")
        fast_pv_body = "\n".join(fast_pv_lines)
        masked_pv_body = "\n".join(masked_pv_lines)
    else:
        stride_decl = """        const int kv_heads = kw_shape[2];
        const size_t w_slot_base = size_t(slots[qt / q_shape[2]]) * size_t(kw_shape[1]) * size_t(kv_heads) * 32u;"""
        fast_qk_body = """                const uint nsh = uint(my_row) * 4u; const uint sg_w = uint(sg * 16);
                simdgroup_half8x8 km, qm;
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const uint go = uint(sg * 2 + g);
                    const half ksc0_0 = half(ks[(w_slot_base >> 3) + size_t(ti0_0 * 4u + go)]), kbi0_0 = half(kb[(w_slot_base >> 3) + size_t(ti0_0 * 4u + go)]);
                    const half ksc1_0 = half(ks[(w_slot_base >> 3) + size_t((ti0_0 + uint(kv_heads)) * 4u + go)]), kbi1_0 = half(kb[(w_slot_base >> 3) + size_t((ti0_0 + uint(kv_heads)) * 4u + go)]);
                    const half ksc0_1 = half(ks[(w_slot_base >> 3) + size_t(ti0_1 * 4u + go)]), kbi0_1 = half(kb[(w_slot_base >> 3) + size_t(ti0_1 * 4u + go)]);
                    const half ksc1_1 = half(ks[(w_slot_base >> 3) + size_t((ti0_1 + uint(kv_heads)) * 4u + go)]), kbi1_1 = half(kb[(w_slot_base >> 3) + size_t((ti0_1 + uint(kv_heads)) * 4u + go)]);
                    #pragma clang loop unroll_count(2)
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint ki = uint(g * 8 + kk);
                        const size_t qo = qbase + size_t(ki * 8u); qm.thread_elements()[0] = half(q[qo]); qm.thread_elements()[1] = half(q[qo + 1u]);
                        const uint w00 = kw[w_slot_base + size_t(ti0_0 * 32u + sg_w + ki)];
                        const uint w10 = kw[w_slot_base + size_t((ti0_0 + uint(kv_heads)) * 32u + sg_w + ki)];
                        km.thread_elements()[0] = metal::fma(half((w00 >> nsh) & 0xFu), ksc0_0, kbi0_0);
                        km.thread_elements()[1] = metal::fma(half((w10 >> nsh) & 0xFu), ksc1_0, kbi1_0);
                        simdgroup_multiply_accumulate(s_acc_0, qm, km, s_acc_0);
                        const uint w01 = kw[w_slot_base + size_t(ti0_1 * 32u + sg_w + ki)];
                        const uint w11 = kw[w_slot_base + size_t((ti0_1 + uint(kv_heads)) * 32u + sg_w + ki)];
                        km.thread_elements()[0] = metal::fma(half((w01 >> nsh) & 0xFu), ksc0_1, kbi0_1);
                        km.thread_elements()[1] = metal::fma(half((w11 >> nsh) & 0xFu), ksc1_1, kbi1_1);
                        simdgroup_multiply_accumulate(s_acc_1, qm, km, s_acc_1);
                    }
                }"""
        masked_qk_body = """                const uint nsh = uint(my_row) * 4u; const uint sg_w = uint(sg * 16);
                simdgroup_half8x8 km, qm;
                #pragma clang loop unroll(disable)
                for (int g = 0; g < 2; ++g) {
                    const uint go = uint(sg * 2 + g);
                    const half ksc0 = v0 ? half(ks[(w_slot_base >> 3) + size_t(ti0 * 4u + go)]) : half(0.0f), kbi0 = v0 ? half(kb[(w_slot_base >> 3) + size_t(ti0 * 4u + go)]) : half(0.0f);
                    const half ksc1 = v1 ? half(ks[(w_slot_base >> 3) + size_t(ti1 * 4u + go)]) : half(0.0f), kbi1 = v1 ? half(kb[(w_slot_base >> 3) + size_t(ti1 * 4u + go)]) : half(0.0f);
                    #pragma clang loop unroll(disable)
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint ki = uint(g * 8 + kk);
                        const size_t qo = qbase + size_t(ki * 8u); qm.thread_elements()[0] = half(q[qo]); qm.thread_elements()[1] = half(q[qo + 1u]);
                        const uint w0 = v0 ? kw[w_slot_base + size_t(ti0 * 32u + sg_w + ki)] : 0u;
                        const uint w1 = v1 ? kw[w_slot_base + size_t(ti1 * 32u + sg_w + ki)] : 0u;
                        km.thread_elements()[0] = v0 ? metal::fma(half((w0 >> nsh) & 0xFu), ksc0, kbi0) : half(0.0f);
                        km.thread_elements()[1] = v1 ? metal::fma(half((w1 >> nsh) & 0xFu), ksc1, kbi1) : half(0.0f);
                        simdgroup_multiply_accumulate(s_acc, qm, km, s_acc);
                    }
                }"""
        fast_pv_lines = [
            "                const size_t wb = w_slot_base + ti * 32u + size_t(sg * 16);",
            "                const uint nsh0 = uint(my_col) * 4u;",
            "                simdgroup_half8x8 vm;",
        ]
        masked_pv_lines = list(fast_pv_lines)
        for g in range(n_groups):
            fast_pv_lines.append("                {")
            fast_pv_lines.append(f"                    const half vsc = half(vs[(w_slot_base >> 3) + ti * 4u + size_t(sg * 2 + {g})]), vbi = half(vb[(w_slot_base >> 3) + ti * 4u + size_t(sg * 2 + {g})]);")
            masked_pv_lines.append("                {")
            masked_pv_lines.append(f"                    const half vsc = vv ? half(vs[(w_slot_base >> 3) + ti * 4u + size_t(sg * 2 + {g})]) : half(0.0f), vbi = vv ? half(vb[(w_slot_base >> 3) + ti * 4u + size_t(sg * 2 + {g})]) : half(0.0f);")
            for k in range(g * 8, g * 8 + 8):
                fast_pv_lines.append(f"                    {{ const uint sh = vw[wb + {k}u] >> nsh0; vm.thread_elements()[0] = metal::fma(half(sh & 0xFu), vsc, vbi); vm.thread_elements()[1] = metal::fma(half((sh >> 4) & 0xFu), vsc, vbi); simdgroup_multiply_accumulate(o_{k}, p_mat, vm, o_{k}); }}")
                masked_pv_lines.append(f"                    {{ const uint sh = (vv ? vw[wb + {k}u] : 0u) >> nsh0; vm.thread_elements()[0] = vv ? metal::fma(half(sh & 0xFu), vsc, vbi) : half(0.0f); vm.thread_elements()[1] = vv ? metal::fma(half((sh >> 4) & 0xFu), vsc, vbi) : half(0.0f); simdgroup_multiply_accumulate(o_{k}, p_mat, vm, o_{k}); }}")
            fast_pv_lines.append("                }")
            masked_pv_lines.append("                }")
        fast_pv_body = "\n".join(fast_pv_lines)
        masked_pv_body = "\n".join(masked_pv_lines)

    o_decls = "\n".join(
        f"        simdgroup_float8x8 o_{k} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
        for k in range(n_tiles)
    )
    o_scale = "\n".join(
        f"            o_{k}.thread_elements()[0] *= keep; o_{k}.thread_elements()[1] *= keep;"
        for k in range(n_tiles)
    )
    epi_stores = "\n".join(
        f"        out[obase + {k * 8}u] = T(o_{k}.thread_elements()[0] * inv_l); "
        f"out[obase + {k * 8 + 1}u] = T(o_{k}.thread_elements()[1] * inv_l);"
        for k in range(n_tiles)
    )

    return f"""
        constexpr float LOG2E = 1.44269504088896340736f;
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int qtkh = int(threadgroup_position_in_grid.z);
        const int qt = qtkh / KV_HEADS;
        const int kh = qtkh % KV_HEADS;
{stride_decl}
        const int start = padding[qt / q_shape[2]];
        const float sc_log2 = scale[0] * LOG2E;

        const int qid = lane >> 2;
        const int my_row = (qid & 4) + ((lane >> 1) & 3);
        const int my_col = ((qid & 2) << 1) + ((lane & 1) << 1);

        const size_t qbase = ((size_t(qt / q_shape[2]) * size_t(q_shape[1]) + size_t(kh * 8 + my_row)) * size_t(q_shape[2]) + size_t(qt % q_shape[2])) * 256u + size_t(sg * {d_sg} + my_col);
{o_decls}

        float row_m = -INFINITY;
        float row_l = 0.0f;
        threadgroup float Sw[2][2][4][32];
        int buf = 0;

        const size_t blk_row = size_t(qt) * size_t(TOPK);
        const bool use_sparse = (SPARSE && (max(0, ends[qt] - start) / 4) > TOPK);
        const int n_blocks = use_sparse ? TOPK : ((max(0, ends[qt] - start) / 4) & ~3);
        bool has_sparse_masked = false;
        for (int bi = 0; bi < n_blocks; bi += 4) {{
            if (use_sparse) {{
                const bool all_pos = (bi + 3 < TOPK)
                    && (blocks[blk_row + size_t(bi)] >= 0)
                    && (blocks[blk_row + size_t(bi + 1)] >= 0)
                    && (blocks[blk_row + size_t(bi + 2)] >= 0)
                    && (blocks[blk_row + size_t(bi + 3)] >= 0);
                if (!all_pos) {{ has_sparse_masked = true; continue; }}
            }}
            simdgroup_float8x8 s_acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s_acc_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            {{
                const int idx_0 = bi + ((my_col < 4) ? 0 : 1);
                const int my_blk_0 = use_sparse ? blocks[blk_row + size_t(idx_0)] : idx_0;
                const uint ti0_0 = uint((start + my_blk_0 * 4 + (my_col & 3)) * kv_heads + kh);
                const int idx_1 = bi + 2 + ((my_col < 4) ? 0 : 1);
                const int my_blk_1 = use_sparse ? blocks[blk_row + size_t(idx_1)] : idx_1;
                const uint ti0_1 = uint((start + my_blk_1 * 4 + (my_col & 3)) * kv_heads + kh);
{fast_qk_body}
            }}
            Sw[buf][sg][0][lane] = s_acc_0.thread_elements()[0]; Sw[buf][sg][1][lane] = s_acc_0.thread_elements()[1];
            Sw[buf][sg][2][lane] = s_acc_1.thread_elements()[0]; Sw[buf][sg][3][lane] = s_acc_1.thread_elements()[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc_0 = (Sw[buf][0][0][lane] + Sw[buf][1][0][lane]) * sc_log2;
            float sc_1 = (Sw[buf][0][1][lane] + Sw[buf][1][1][lane]) * sc_log2;
            float sc_2 = (Sw[buf][0][2][lane] + Sw[buf][1][2][lane]) * sc_log2;
            float sc_3 = (Sw[buf][0][3][lane] + Sw[buf][1][3][lane]) * sc_log2;
            buf ^= 1;
            float tile_m = metal::max(metal::max(sc_0, sc_1), metal::max(sc_2, sc_3));
            tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(1)));
            tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(8)));
            const float next_m = metal::max(row_m, tile_m);
            const float keep = (row_l > 0.0f && next_m > -INFINITY) ? fast::exp2(row_m - next_m) : 0.0f;
            const float pv_0 = (sc_0 > -INFINITY) ? fast::exp2(sc_0 - next_m) : 0.0f;
            const float pv_1 = (sc_1 > -INFINITY) ? fast::exp2(sc_1 - next_m) : 0.0f;
            const float pv_2 = (sc_2 > -INFINITY) ? fast::exp2(sc_2 - next_m) : 0.0f;
            const float pv_3 = (sc_3 > -INFINITY) ? fast::exp2(sc_3 - next_m) : 0.0f;
            float l_add = (pv_0 + pv_1) + (pv_2 + pv_3);
            l_add += simd_shuffle_xor(l_add, ushort(1));
            l_add += simd_shuffle_xor(l_add, ushort(8));
            row_l = metal::fma(row_l, keep, l_add); row_m = next_m;
            const half2 ph_0 = half2(half(pv_0), half(pv_1));
            const half2 ph_1 = half2(half(pv_2), half(pv_3));
{o_scale}
            #pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {{
                const half2 ph = (h == 0) ? ph_0 : ph_1;
                simdgroup_half8x8 p_mat; p_mat.thread_elements()[0] = ph.x; p_mat.thread_elements()[1] = ph.y;
                const int idx_v = bi + h * 2 + ((my_row < 4) ? 0 : 1);
                const int my_blk = use_sparse ? blocks[blk_row + size_t(idx_v)] : idx_v;
                const int kv = start + my_blk * 4 + (my_row & 3);
                const size_t ti = size_t(kv) * size_t(kv_heads) + size_t(kh);
{fast_pv_body}
            }}
        }}

        const int n_valid2 = max(0, ends[qt] - start);
        const int complete2 = n_valid2 / 4;
        const int tail_start = use_sparse ? (complete2 * 4) : ((complete2 & ~3) * 4);
        const int n_sm_iters = has_sparse_masked ? ((TOPK + 1) / 2) : 0;
        const int n_dt_iters = (n_valid2 > tail_start) ? ((n_valid2 - tail_start + 7) / 8) : 0;
        const int n_m_iters = n_sm_iters + n_dt_iters;
        for (int mi = 0; mi < n_m_iters; ++mi) {{
            const bool m_is_dense = (mi >= n_sm_iters);
            int mblk_a = -1, mblk_b = -1, m_base = 0;
            if (m_is_dense) {{
                m_base = tail_start + (mi - n_sm_iters) * 8;
            }} else {{
                const int b4 = (mi >> 1) * 4;
                const bool all_pos = (b4 + 3 < TOPK)
                    && (blocks[blk_row + size_t(b4)] >= 0)
                    && (blocks[blk_row + size_t(b4 + 1)] >= 0)
                    && (blocks[blk_row + size_t(b4 + 2)] >= 0)
                    && (blocks[blk_row + size_t(b4 + 3)] >= 0);
                if (all_pos) continue;
                const int idx0 = mi * 2;
                mblk_a = (idx0 < TOPK) ? blocks[blk_row + size_t(idx0)] : -1;
                mblk_b = (idx0 + 1 < TOPK) ? blocks[blk_row + size_t(idx0 + 1)] : -1;
                if (mblk_a < 0 && mblk_b < 0) continue;
            }}
            simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            {{
                const int mb_k = (my_col < 4) ? mblk_a : mblk_b;
                const int p0 = m_base + my_col; const int p1 = p0 + 1;
                const bool v0 = m_is_dense ? (p0 < n_valid2) : (mb_k >= 0);
                const bool v1 = m_is_dense ? (p1 < n_valid2) : (mb_k >= 0);
                const int key0 = v0 ? (start + (m_is_dense ? p0 : (mb_k * 4 + (my_col & 3)))) : 0;
                const int key1 = v1 ? (start + (m_is_dense ? p1 : (mb_k * 4 + (my_col & 3) + 1))) : 0;
                const uint ti0 = uint(key0 * kv_heads + kh), ti1 = uint(key1 * kv_heads + kh);
{masked_qk_body}
            }}
            Sw[buf][sg][0][lane] = s_acc.thread_elements()[0]; Sw[buf][sg][1][lane] = s_acc.thread_elements()[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc_0 = (Sw[buf][0][0][lane] + Sw[buf][1][0][lane]) * sc_log2;
            float sc_1 = (Sw[buf][0][1][lane] + Sw[buf][1][1][lane]) * sc_log2;
            buf ^= 1;
            if (m_is_dense) {{
                if ((m_base + my_col) >= n_valid2) sc_0 = -INFINITY;
                if ((m_base + my_col + 1) >= n_valid2) sc_1 = -INFINITY;
            }} else {{
                if (((my_col < 4) ? mblk_a : mblk_b) < 0) {{ sc_0 = -INFINITY; sc_1 = -INFINITY; }}
            }}
            float tile_m = metal::max(sc_0, sc_1);
            tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(1)));
            tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(8)));
            const float next_m = metal::max(row_m, tile_m);
            const float keep = (row_l > 0.0f && next_m > -INFINITY) ? fast::exp2(row_m - next_m) : 0.0f;
            const float pv_0 = (sc_0 > -INFINITY) ? fast::exp2(sc_0 - next_m) : 0.0f;
            const float pv_1 = (sc_1 > -INFINITY) ? fast::exp2(sc_1 - next_m) : 0.0f;
            float l_add = pv_0 + pv_1;
            l_add += simd_shuffle_xor(l_add, ushort(1));
            l_add += simd_shuffle_xor(l_add, ushort(8));
            row_l = metal::fma(row_l, keep, l_add); row_m = next_m;
            const half2 ph_0 = half2(half(pv_0), half(pv_1));
{o_scale}
            {{
                simdgroup_half8x8 p_mat; p_mat.thread_elements()[0] = ph_0.x; p_mat.thread_elements()[1] = ph_0.y;
                const int mb_v = (my_row < 4) ? mblk_a : mblk_b;
                const int pv = m_base + my_row;
                const bool vv = m_is_dense ? (pv < n_valid2) : (mb_v >= 0);
                const int kv = vv ? (start + (m_is_dense ? pv : (mb_v * 4 + (my_row & 3)))) : 0;
                const size_t ti = size_t(kv) * size_t(kv_heads) + size_t(kh);
{masked_pv_body}
            }}
        }}

        const float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;
        const size_t obase = (size_t(qt) * size_t(q_shape[1]) + size_t(kh * 8 + my_row)) * 256u + size_t(sg * {d_sg} + my_col);
{epi_stores}
    """


def _mma_qk_ilp2_fast(bits: int, n_tiles: int, d_sg: int, *, is_dense: bool) -> str:
    """Interleaved 2-accumulator (`s_acc_0`, `s_acc_1`) all-valid 4-SG Q@K^T (0 B Mach-O spill)."""
    lines: list[str] = ["        {"]
    for h in (0, 1):
        if not is_dense:
            lines.append(f"            const int my_blk_{h} = (my_col < 4) ? blk{h * 2} : blk{h * 2 + 1};")
            lines.append(f"            const int k0_{h} = start + my_blk_{h} * 4 + (my_col & 3); const int k1_{h} = k0_{h} + 1;")
        else:
            lines.append(f"            const int k0_{h} = start + k0 + {h * 8} + my_col; const int k1_{h} = k0_{h} + 1;")

    if bits == 16:
        for h in (0, 1):
            lines.append(f"            const size_t kb0_{h} = slot_base + (size_t(k0_{h}) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(sg * {d_sg} + my_row);")
            lines.append(f"            const size_t kb1_{h} = slot_base + (size_t(k1_{h}) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(sg * {d_sg} + my_row);")
        lines.append("            simdgroup_half8x8 km0, km1;")
        for k in range(n_tiles):
            off = k * 8
            lines.append(f"            km0.thread_elements()[0] = half(k[kb0_0 + {off}u]); km0.thread_elements()[1] = half(k[kb1_0 + {off}u]); simdgroup_multiply_accumulate(s_acc_0, q_{k}, km0, s_acc_0);")
            lines.append(f"            km1.thread_elements()[0] = half(k[kb0_1 + {off}u]); km1.thread_elements()[1] = half(k[kb1_1 + {off}u]); simdgroup_multiply_accumulate(s_acc_1, q_{k}, km1, s_acc_1);")
    elif bits == 8:
        for h in (0, 1):
            lines.append(f"            const size_t ti0_{h} = size_t(k0_{h}) * size_t(kv_heads) + size_t(kh), ti1_{h} = size_t(k1_{h}) * size_t(kv_heads) + size_t(kh);")
            lines.append(f"            const size_t wb0_{h} = ti0_{h} * 256u + size_t(sg * {d_sg} + my_row);")
            lines.append(f"            const size_t wb1_{h} = ti1_{h} * 256u + size_t(sg * {d_sg} + my_row);")
            lines.append(f"            const half ksc0_{h} = half(ks[s_slot_base + ti0_{h} * 4u + size_t(sg)]), kbi0_{h} = half(kb[s_slot_base + ti0_{h} * 4u + size_t(sg)]);")
            lines.append(f"            const half ksc1_{h} = half(ks[s_slot_base + ti1_{h} * 4u + size_t(sg)]), kbi1_{h} = half(kb[s_slot_base + ti1_{h} * 4u + size_t(sg)]);")
        lines.append("            simdgroup_half8x8 km;")
        for k in range(n_tiles):
            off = k * 8
            lines.append(f"            km.thread_elements()[0] = metal::fma(half(kw_u8[wb0_0 + {off}u]), ksc0_0, kbi0_0); km.thread_elements()[1] = metal::fma(half(kw_u8[wb1_0 + {off}u]), ksc1_0, kbi1_0); simdgroup_multiply_accumulate(s_acc_0, q_{k}, km, s_acc_0);")
            lines.append(f"            km.thread_elements()[0] = metal::fma(half(kw_u8[wb0_1 + {off}u]), ksc0_1, kbi0_1); km.thread_elements()[1] = metal::fma(half(kw_u8[wb1_1 + {off}u]), ksc1_1, kbi1_1); simdgroup_multiply_accumulate(s_acc_1, q_{k}, km, s_acc_1);")
    else:
        lines.append("            const uint nsh = uint(my_row) * 4u;")
        for h in (0, 1):
            lines.append(f"            const size_t ti0_{h} = size_t(k0_{h}) * size_t(kv_heads) + size_t(kh), ti1_{h} = size_t(k1_{h}) * size_t(kv_heads) + size_t(kh);")
            lines.append(f"            const size_t wb0_{h} = w_slot_base + ti0_{h} * 32u + size_t(sg * {d_sg // 8});")
            lines.append(f"            const size_t wb1_{h} = w_slot_base + ti1_{h} * 32u + size_t(sg * {d_sg // 8});")
            lines.append(f"            const half ksc0_{h} = half(ks[s_slot_base + ti0_{h} * 4u + size_t(sg)]), kbi0_{h} = half(kb[s_slot_base + ti0_{h} * 4u + size_t(sg)]);")
            lines.append(f"            const half ksc1_{h} = half(ks[s_slot_base + ti1_{h} * 4u + size_t(sg)]), kbi1_{h} = half(kb[s_slot_base + ti1_{h} * 4u + size_t(sg)]);")
        lines.append("            simdgroup_half8x8 km;")
        for k in range(n_tiles):
            lines.append(
                f"            {{ const uint w00 = kw[wb0_0 + {k}u], w10 = kw[wb1_0 + {k}u], w01 = kw[wb0_1 + {k}u], w11 = kw[wb1_1 + {k}u]; "
                f"km.thread_elements()[0] = metal::fma(half((w00 >> nsh) & 0xFu), ksc0_0, kbi0_0); "
                f"km.thread_elements()[1] = metal::fma(half((w10 >> nsh) & 0xFu), ksc1_0, kbi1_0); "
                f"simdgroup_multiply_accumulate(s_acc_0, q_{k}, km, s_acc_0); "
                f"km.thread_elements()[0] = metal::fma(half((w01 >> nsh) & 0xFu), ksc0_1, kbi0_1); "
                f"km.thread_elements()[1] = metal::fma(half((w11 >> nsh) & 0xFu), ksc1_1, kbi1_1); "
                f"simdgroup_multiply_accumulate(s_acc_1, q_{k}, km, s_acc_1); }}"
            )
    lines.append("        }")
    return "\n".join(lines)


def _mma_pv_half(
    bits: int,
    n_tiles: int,
    d_sg: int,
    p_name: str,
    blk_a: str,
    blk_b: str,
    *,
    is_dense: bool,
    dense_base: str,
    all_valid: bool,
) -> str:
    lines: list[str] = ["        {"]
    if not is_dense:
        lines.append(f"            const int my_blk = (my_row < 4) ? {blk_a} : {blk_b};")
        if all_valid:
            lines.append("            const int kv = start + my_blk * 4 + (my_row & 3);")
            v_c = "true"
        else:
            lines.append("            const bool vv = (my_blk >= 0); const int kv = vv ? (start + my_blk * 4 + (my_row & 3)) : 0;")
            v_c = "vv"
    else:
        lines.append(f"            const int pv = {dense_base} + my_row;")
        if all_valid:
            lines.append("            const int kv = start + pv;")
            v_c = "true"
        else:
            lines.append("            const bool vv = (pv < n_valid); const int kv = vv ? (start + pv) : 0;")
            v_c = "vv"

    n_groups = d_sg // 64
    if bits == 16:
        lines.append(f"            const size_t vb_off = slot_base + (size_t(kv) * size_t(kv_heads) + size_t(kh)) * 256u + size_t(sg * {d_sg} + my_col);")
        lines.append("            simdgroup_half8x8 vm;")
        for k in range(n_tiles):
            off = k * 8
            if all_valid:
                lines.append(f"            vm.thread_elements()[0] = half(v[vb_off + {off}u]); vm.thread_elements()[1] = half(v[vb_off + {off + 1}u]);")
            else:
                lines.append(f"            vm.thread_elements()[0] = {v_c} ? half(v[vb_off + {off}u]) : half(0.0f); vm.thread_elements()[1] = {v_c} ? half(v[vb_off + {off + 1}u]) : half(0.0f);")
            lines.append(f"            simdgroup_multiply_accumulate(o_{k}, {p_name}, vm, o_{k});")
    elif bits == 8:
        lines.append("            const size_t ti = size_t(kv) * size_t(kv_heads) + size_t(kh);")
        lines.append(f"            const size_t wb = ti * 128u + size_t(sg * {d_sg // 2} + (my_col >> 1));")
        lines.append("            simdgroup_half8x8 vm;")
        for g in range(n_groups):
            g_off = f"size_t(sg * {n_groups} + {g})"
            lines.append("            {")
            if all_valid:
                lines.append(f"                const half vsc = half(vs[s_slot_base + ti * 4u + {g_off}]), vbi = half(vb[s_slot_base + ti * 4u + {g_off}]);")
            else:
                lines.append(f"                const half vsc = {v_c} ? half(vs[s_slot_base + ti * 4u + {g_off}]) : half(0.0f), vbi = {v_c} ? half(vb[s_slot_base + ti * 4u + {g_off}]) : half(0.0f);")
            for k in range(g * 8, g * 8 + 8):
                off2 = k * 4
                if all_valid:
                    lines.append(f"                {{ const uchar2 v2 = vw_u8_2[wb + {off2}u]; vm.thread_elements()[0] = metal::fma(half(v2.x), vsc, vbi); vm.thread_elements()[1] = metal::fma(half(v2.y), vsc, vbi); simdgroup_multiply_accumulate(o_{k}, {p_name}, vm, o_{k}); }}")
                else:
                    lines.append(f"                {{ const uchar2 v2 = {v_c} ? vw_u8_2[wb + {off2}u] : uchar2(0); vm.thread_elements()[0] = {v_c} ? metal::fma(half(v2.x), vsc, vbi) : half(0.0f); vm.thread_elements()[1] = {v_c} ? metal::fma(half(v2.y), vsc, vbi) : half(0.0f); simdgroup_multiply_accumulate(o_{k}, {p_name}, vm, o_{k}); }}")
            lines.append("            }")
    else:
        lines.append("            const size_t ti = size_t(kv) * size_t(kv_heads) + size_t(kh);")
        lines.append(f"            const size_t wb = w_slot_base + ti * 32u + size_t(sg * {d_sg // 8});")
        lines.append("            const uint nsh0 = uint(my_col) * 4u;")
        lines.append("            simdgroup_half8x8 vm;")
        for g in range(n_groups):
            g_off = f"size_t(sg * {n_groups} + {g})"
            lines.append("            {")
            if all_valid:
                lines.append(f"                const half vsc = half(vs[s_slot_base + ti * 4u + {g_off}]), vbi = half(vb[s_slot_base + ti * 4u + {g_off}]);")
            else:
                lines.append(f"                const half vsc = {v_c} ? half(vs[s_slot_base + ti * 4u + {g_off}]) : half(0.0f), vbi = {v_c} ? half(vb[s_slot_base + ti * 4u + {g_off}]) : half(0.0f);")
            for k in range(g * 8, g * 8 + 8):
                if all_valid:
                    lines.append(f"                {{ const uint sh = vw[wb + {k}u] >> nsh0; vm.thread_elements()[0] = metal::fma(half(sh & 0xFu), vsc, vbi); vm.thread_elements()[1] = metal::fma(half((sh >> 4) & 0xFu), vsc, vbi); simdgroup_multiply_accumulate(o_{k}, {p_name}, vm, o_{k}); }}")
                else:
                    lines.append(f"                {{ const uint sh = ({v_c} ? vw[wb + {k}u] : 0u) >> nsh0; vm.thread_elements()[0] = {v_c} ? metal::fma(half(sh & 0xFu), vsc, vbi) : half(0.0f); vm.thread_elements()[1] = {v_c} ? metal::fma(half((sh >> 4) & 0xFu), vsc, vbi) : half(0.0f); simdgroup_multiply_accumulate(o_{k}, {p_name}, vm, o_{k}); }}")
            lines.append("            }")
    lines.append("        }")
    return "\n".join(lines)


def _mma_tile_step(
    bits: int,
    n_sg: int,
    *,
    is_dense: bool,
    all_valid: bool,
    single_half: bool = False,
    blk_a_name: str = "blk0",
    blk_b_name: str = "blk1",
    dense_var: str = "k0",
) -> str:
    d_sg = 256 // n_sg
    n_tiles = d_sg // 8
    n_halves = 1 if single_half else 2
    lines: list[str] = []

    if n_sg == 4 and all_valid and n_halves == 2:
        lines.append("        simdgroup_float8x8 s_acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);")
        lines.append("        simdgroup_float8x8 s_acc_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);")
        lines.append(_mma_qk_ilp2_fast(bits, n_tiles, d_sg, is_dense=is_dense))
        for h in range(n_halves):
            lines.append(
                f"        Sw[buf][sg][{h * 2}][lane] = s_acc_{h}.thread_elements()[0]; "
                f"Sw[buf][sg][{h * 2 + 1}][lane] = s_acc_{h}.thread_elements()[1];"
            )
    else:
        for h in range(n_halves):
            lines.append(f"        simdgroup_float8x8 s_acc_{h} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);")
            ba = blk_a_name if single_half else f"blk{h * 2}"
            bb = blk_b_name if single_half else f"blk{h * 2 + 1}"
            db = dense_var if h == 0 else f"({dense_var} + {h * 8})"
            lines.append(_mma_qk_half(bits, n_tiles, d_sg, f"s_acc_{h}", ba, bb, is_dense=is_dense, dense_base=db, all_valid=all_valid))
        for h in range(n_halves):
            lines.append(
                f"        Sw[buf][sg][{h * 2}][lane] = s_acc_{h}.thread_elements()[0]; "
                f"Sw[buf][sg][{h * 2 + 1}][lane] = s_acc_{h}.thread_elements()[1];"
            )
    lines.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")

    n_scores = n_halves * 2
    for s in range(n_scores):
        if n_sg == 4:
            expr = f"((Sw[buf][0][{s}][lane] + Sw[buf][1][{s}][lane]) + (Sw[buf][2][{s}][lane] + Sw[buf][3][{s}][lane]))"
        else:
            expr = f"(Sw[buf][0][{s}][lane] + Sw[buf][1][{s}][lane])"
        lines.append(f"        float sc_{s} = {expr} * sc_log2;")
    lines.append("        buf ^= 1;")

    if not all_valid:
        for h in range(n_halves):
            ba = blk_a_name if single_half else f"blk{h * 2}"
            bb = blk_b_name if single_half else f"blk{h * 2 + 1}"
            db = dense_var if h == 0 else f"({dense_var} + {h * 8})"
            if not is_dense:
                lines.append(f"        if (((my_col < 4) ? {ba} : {bb}) < 0) {{ sc_{h * 2} = -INFINITY; sc_{h * 2 + 1} = -INFINITY; }}")
            else:
                lines.append(f"        if (({db} + my_col) >= n_valid) sc_{h * 2} = -INFINITY;")
                lines.append(f"        if (({db} + my_col + 1) >= n_valid) sc_{h * 2 + 1} = -INFINITY;")

    if n_scores == 2:
        lines.append("        float tile_m = metal::max(sc_0, sc_1);")
    else:
        lines.append("        float tile_m = metal::max(metal::max(sc_0, sc_1), metal::max(sc_2, sc_3));")
    lines.append("        tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(1)));")
    lines.append("        tile_m = metal::max(tile_m, simd_shuffle_xor(tile_m, ushort(8)));")
    lines.append("        const float next_m = metal::max(row_m, tile_m);")
    lines.append("        const float keep = (row_l > 0.0f && next_m > -INFINITY) ? fast::exp2(row_m - next_m) : 0.0f;")
    for s in range(n_scores):
        lines.append(f"        const float pv_{s} = (sc_{s} > -INFINITY) ? fast::exp2(sc_{s} - next_m) : 0.0f;")
    if n_scores == 2:
        lines.append("        float l_add = pv_0 + pv_1;")
    else:
        lines.append("        float l_add = (pv_0 + pv_1) + (pv_2 + pv_3);")
    lines.append("        l_add += simd_shuffle_xor(l_add, ushort(1));")
    lines.append("        l_add += simd_shuffle_xor(l_add, ushort(8));")
    lines.append("        row_l = metal::fma(row_l, keep, l_add); row_m = next_m;")

    for k in range(n_tiles):
        lines.append(f"        o_{k}.thread_elements()[0] *= keep; o_{k}.thread_elements()[1] *= keep;")

    for h in range(n_halves):
        ba = blk_a_name if single_half else f"blk{h * 2}"
        bb = blk_b_name if single_half else f"blk{h * 2 + 1}"
        db = dense_var if h == 0 else f"({dense_var} + {h * 8})"
        lines.append(
            f"        simdgroup_half8x8 p_mat_{h}; "
            f"p_mat_{h}.thread_elements()[0] = half(pv_{h * 2}); "
            f"p_mat_{h}.thread_elements()[1] = half(pv_{h * 2 + 1});"
        )
        lines.append(_mma_pv_half(bits, n_tiles, d_sg, f"p_mat_{h}", ba, bb, is_dense=is_dense, dense_base=db, all_valid=all_valid))
    return "\n".join(lines)


def _gqa8_mma_source(bits: int, n_sg: int) -> tuple[str, list[str]]:
    """Build MSL source and input list for `Q_TILE=1` GQA-8 `simdgroup_half8x8` (`TILE_K=16`) kernel (`fs-nje0`)."""
    if bits not in (16, 8, 4):
        raise ValueError(f"GQA-8 MMA kernel requires bits in (16, 8, 4), got {bits}")
    if n_sg not in (2, 4):
        raise ValueError(f"GQA-8 MMA kernel requires n_sg in (2, 4), got {n_sg}")

    in_names = (
        ["q", "k", "v", "slots", "ends", "padding", "blocks", "scale"]
        if bits == 16
        else ["q", "kw", "ks", "kb", "vw", "vs", "vb", "slots", "ends", "padding", "blocks", "scale"]
    )
    if n_sg == 2:
        return _gqa8_mma_sg2_source(bits), in_names

    d_sg = 256 // n_sg
    n_tiles = d_sg // 8
    q_o_init = (
        f"        const size_t qbase = ((size_t(b) * size_t(heads) + size_t(kh * 8 + my_row)) * size_t(t_len) + size_t(t)) * 256u\n"
        f"                           + size_t(sg * {d_sg} + my_col);\n"
        + "\n".join(
            f"        simdgroup_half8x8 q_{k}; q_{k}.thread_elements()[0] = half(q[qbase + {k * 8}u]); "
            f"q_{k}.thread_elements()[1] = half(q[qbase + {k * 8 + 1}u]);\n"
            f"        simdgroup_float8x8 o_{k} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
            for k in range(n_tiles)
        )
    )
    epilogue = "\n".join(
        [
            "        const float inv_l = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;",
            f"        const size_t obase = (size_t(qt) * size_t(heads) + size_t(kh * 8 + my_row)) * 256u + size_t(sg * {d_sg} + my_col);",
        ]
        + [
            f"        out[obase + {k * 8}u] = T(o_{k}.thread_elements()[0] * inv_l); "
            f"out[obase + {k * 8 + 1}u] = T(o_{k}.thread_elements()[1] * inv_l);"
            for k in range(n_tiles)
        ]
    )
    sparse_fast = _mma_tile_step(bits, n_sg, is_dense=False, all_valid=True)
    sparse_masked = _mma_tile_step(bits, n_sg, is_dense=False, all_valid=False, single_half=True, blk_a_name="mblk_a", blk_b_name="mblk_b")
    dense_fast = _mma_tile_step(bits, n_sg, is_dense=True, all_valid=True)
    dense_tail = _mma_tile_step(bits, n_sg, is_dense=True, all_valid=False, single_half=True, dense_var="kt")

    source = f"""
        constexpr float LOG2E = 1.44269504088896340736f;
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int qtkh = int(threadgroup_position_in_grid.z);
        const int heads = q_shape[1];
        const int t_len = q_shape[2];
        const int qt = qtkh / KV_HEADS;
        const int kh = qtkh % KV_HEADS;
        const int b = qt / t_len;
        const int t = qt % t_len;
        {_mma_stride_decls(bits)}
        const int start = padding[b];
        const int n_valid = max(0, ends[qt] - start);
        const int complete = n_valid / 4;
        const float sc_log2 = scale[0] * LOG2E;

        const int qid = lane >> 2;
        const int my_row = (qid & 4) + ((lane >> 1) & 3);
        const int my_col = ((qid & 2) << 1) + ((lane & 1) << 1);

{q_o_init}

        float row_m = -INFINITY;
        float row_l = 0.0f;
        threadgroup float Sw[2][{n_sg}][4][32];
        int buf = 0;

        int tail_start = n_valid;
        if (SPARSE && complete > TOPK) {{
            const size_t blk_row = size_t(qt) * size_t(TOPK);
            for (int bi = 0; bi < TOPK; bi += 4) {{
                const int blk0 = blocks[blk_row + size_t(bi)];
                const int blk1 = (bi + 1 < TOPK) ? blocks[blk_row + size_t(bi + 1)] : -1;
                const int blk2 = (bi + 2 < TOPK) ? blocks[blk_row + size_t(bi + 2)] : -1;
                const int blk3 = (bi + 3 < TOPK) ? blocks[blk_row + size_t(bi + 3)] : -1;
                if (blk0 < 0 && blk1 < 0 && blk2 < 0 && blk3 < 0) continue;
                if (blk0 >= 0 && blk1 >= 0 && blk2 >= 0 && blk3 >= 0) {{
{sparse_fast}
                }} else {{
                    for (int bj = 0; bj < 4; bj += 2) {{
                        const int mblk_a = (bi + bj < TOPK) ? blocks[blk_row + size_t(bi + bj)] : -1;
                        const int mblk_b = (bi + bj + 1 < TOPK) ? blocks[blk_row + size_t(bi + bj + 1)] : -1;
                        if (mblk_a < 0 && mblk_b < 0) continue;
{sparse_masked}
                    }}
                }}
            }}
            tail_start = complete * 4;
        }} else {{
            int k0 = 0;
            for (; k0 + 16 <= n_valid; k0 += 16) {{
{dense_fast}
            }}
            tail_start = k0;
        }}

        for (int kt = tail_start; kt < n_valid; kt += 8) {{
{dense_tail}
        }}

{epilogue}
    """
    return source, in_names


@lru_cache(maxsize=8)
def _gqa8_mma_kernel(bits: int, n_sg: int):
    """Cached Metal kernel for `Q_TILE=1` GQA-8 `simdgroup_half8x8` (`TILE_K=16`) sparse prefill (`fs-nje0`)."""
    source, in_names = _gqa8_mma_source(bits, n_sg)
    return mx.fast.metal_kernel(
        name=f"qwen4_indexed_prefill_gqa8_mma_b{bits}_sg{n_sg}",
        input_names=in_names,
        output_names=["out"],
        header=_GQA8_MMA_HEADER,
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

        if (
            bt >= _GQA8_MMA_MIN_BT
            and q.dtype in (mx.bfloat16, mx.float16)
            and (selection is None or topk > 0)
        ):
            n_sg = _GQA8_MMA_NSG_BY_BITS[eff_bits]
            out = _gqa8_mma_kernel(eff_bits, n_sg)(
                inputs=inputs,
                template=[
                    ("T", q.dtype),
                    ("SPARSE", selection is not None),
                    ("TOPK", topk),
                    ("KV_HEADS", h_kv),
                ],
                grid=(32, n_sg, bt * h_kv),
                threadgroup=(32, n_sg, 1),
                output_shapes=[(b, t, h * d)],
                output_dtypes=[q.dtype],
            )[0]
            if is_quant and use_quarot:
                out = get_hadamard_bank(256).transform(out.reshape(b, t, h, d), inverse=True).reshape(b, t, h * d)
            return out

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
