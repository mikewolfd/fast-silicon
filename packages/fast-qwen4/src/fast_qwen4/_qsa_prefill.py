"""Attention over slot-major KV banks without gathering a new bank per query.

Supports both uncompressed `BF16`/`FP16` banks and MLX affine quantized `Q8 g64` / `Q4-QuaRot g64`
banks (`fs-efa0`), unpacking directly inside SIMD registers (`8` elems/lane, `grp = lane >> 3`)
with FP32 online softmax accumulation. For `q4_quarot`, inverse `FWHT-64` runs on the output
immediately before returning so callers apply `sigmoid(gate)` strictly post-inverse-FWHT.
"""

from functools import lru_cache

import mlx.core as mx

from fast_shared.kv_quant import get_hadamard_bank


@lru_cache(maxsize=1)
def _kernel():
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
        const int tail = SPARSE ? end - start - complete * RATIO : 0;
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


@lru_cache(maxsize=4)
def _quant_kernel(bits: int):
    """Zero-copy quantized (`Q8 g64` / `Q4 g64`) slot-major QSA prefill kernel (`fs-efa0`)."""
    if bits not in (4, 8):
        raise ValueError(f"quantized indexed_prefill requires bits in (4, 8), got {bits}")
    if bits == 8:
        stride_decls = """
        const int kv_heads = kw_shape[2];
        const int grp = lane >> 3;
        const size_t w_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 64u;
        const size_t s_slot_base = size_t(slots[b]) * size_t(kw_shape[1]) * size_t(kv_heads) * 4u;
        """
        load_k_and_dot = """
            const size_t t_idx = size_t(key) * size_t(kv_heads) + size_t(kh);
            const size_t w_base = w_slot_base + t_idx * 64u + size_t(lane) * 2u;
            const size_t s_idx  = s_slot_base + t_idx * 4u + size_t(grp);
            const float ksc = float(ks[s_idx]);
            const float kbi = float(kb[s_idx]);
            const uint w0 = kw[w_base + 0u];
            const uint w1 = kw[w_base + 1u];
            float dot = 0.0f;
            dot = metal::fma(qr[0], metal::fma(float( w0        & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[1], metal::fma(float((w0 >>  8) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[2], metal::fma(float((w0 >> 16) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[3], metal::fma(float((w0 >> 24) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[4], metal::fma(float( w1        & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[5], metal::fma(float((w1 >>  8) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[6], metal::fma(float((w1 >> 16) & 0xFFu), ksc, kbi), dot);
            dot = metal::fma(qr[7], metal::fma(float((w1 >> 24) & 0xFFu), ksc, kbi), dot);
        """
        acc_v = """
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
        load_k_and_dot = """
            const size_t t_idx = size_t(key) * size_t(kv_heads) + size_t(kh);
            const size_t w_idx = w_slot_base + t_idx * 32u + size_t(lane);
            const size_t s_idx = s_slot_base + t_idx * 4u + size_t(grp);
            const float ksc = float(ks[s_idx]);
            const float kbi = float(kb[s_idx]);
            const uint kw0 = kw[w_idx];
            float dot = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                float kf = metal::fma(float((kw0 >> (d * 4u)) & 0xFu), ksc, kbi);
                dot = metal::fma(qr[d], kf, dot);
            }
        """
        acc_v = """
            const float vsc = float(vs[s_idx]);
            const float vbi = float(vb[s_idx]);
            const uint vw0 = vw[w_idx];
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                float vf = metal::fma(float((vw0 >> (d * 4u)) & 0xFu), vsc, vbi);
                partial[d] = metal::fma(partial[d], keep, add * vf);
            }
        """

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
        const int complete = max(0, end - start) / RATIO;
        const int keys = SPARSE ? min(complete, TOPK) * RATIO : max(0, end - start);
        const int tail = SPARSE ? end - start - complete * RATIO : 0;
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
    return mx.fast.metal_kernel(
        name=f"qwen4_indexed_attention_prefill_q{bits}_g64",
        input_names=["q", "kw", "ks", "kb", "vw", "vs", "vb", "slots", "ends", "padding", "blocks", "scale"],
        output_names=["out"],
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
):
    b, h, t, d = q.shape
    blocks = mx.array([0], dtype=mx.int32)
    ratio, topk = 1, 1
    if selection is not None:
        # Move negative sentinels past the valid blocks. Queries below the
        # budget take the contiguous prefix and never enter the indexed path.
        blocks = mx.contiguous(mx.sort(selection.blocks, axis=-1).astype(mx.int32))
        ratio, topk = int(selection.ratio), int(blocks.shape[-1])

    is_quant = isinstance(k, (tuple, list))
    if is_quant:
        if not isinstance(v, (tuple, list)):
            raise TypeError("quantized indexed_prefill requires quantized tuple v bank")
        eff_bits = (4 if int(k[0].shape[3]) == 32 else 8) if bits is None else int(bits)
        q_in = get_hadamard_bank(256).transform(q, inverse=False) if use_quarot else q
        out = _quant_kernel(eff_bits)(
            inputs=[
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
            ],
            template=[
                ("T", q.dtype),
                ("SPARSE", selection is not None),
                ("RATIO", ratio),
                ("TOPK", topk),
            ],
            grid=(1024, b * t, h),
            threadgroup=(1024, 1, 1),
            output_shapes=[(b, t, h * d)],
            output_dtypes=[q.dtype],
        )[0]
        if use_quarot:
            out = get_hadamard_bank(256).transform(out.reshape(b, t, h, d), inverse=True).reshape(b, t, h * d)
        return out

    return _kernel()(
        inputs=[
            q,
            k,
            v,
            mx.array(slots, dtype=mx.int32),
            ends,
            padding,
            blocks,
            mx.array([scale], dtype=mx.float32),  # guard: allow-fp32
        ],
        template=[
            ("T", q.dtype),
            ("SPARSE", selection is not None),
            ("RATIO", ratio),
            ("TOPK", topk),
        ],
        grid=(1024, b * t, h),
        threadgroup=(1024, 1, 1),
        output_shapes=[(b, t, h * d)],
        output_dtypes=[q.dtype],
    )[0]
