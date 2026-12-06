"""Attention over slot-major KV banks without gathering a new bank per query."""

from functools import lru_cache

import mlx.core as mx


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


def indexed_prefill(q, k, v, slots, ends, padding, scale, selection=None):
    b, h, t, d = q.shape
    blocks = mx.array([0], dtype=mx.int32)
    ratio, topk = 1, 1
    if selection is not None:
        # Move negative sentinels past the valid blocks. Queries below the
        # budget take the contiguous prefix and never enter the indexed path.
        blocks = mx.sort(selection.blocks, axis=-1)
        ratio, topk = selection.ratio, blocks.shape[-1]
    return _kernel()(
        inputs=[
            q,
            k,
            v,
            mx.array(slots, dtype=mx.int32),
            ends,
            padding,
            blocks,
            mx.array([scale], dtype=mx.float32),
        ],  # guard: allow-fp32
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
