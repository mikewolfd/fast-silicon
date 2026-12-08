"""Metal epilogues for the BF16, 4-stream Qwen4 single-token decode path."""

from functools import lru_cache
import struct

import mlx.core as mx
import mlx.nn as nn


_SIGMOID = r"""
inline float sigmoid_abs(float x, bool round_exp) {
    float e = metal::precise::exp(metal::abs(x));
    if (round_exp) {
        bfloat denom = bfloat(1.0f + float(bfloat(e)));
        bfloat inv = bfloat(1.0f / float(denom));
        return x < 0.0f ? float(inv) : float(bfloat(1.0f - float(inv)));
    }
    float inv = 1.0f / (1.0f + e);
    return x < 0.0f ? inv : 1.0f - inv;
}
"""

_MOE_WRITE_PRE = r"""
    bfloat sc[8];
    for (uint e = 0; e < 8; ++e) sc[e] = scores[e];
    bfloat shg = shared_gate[0];
    bfloat gt = gates[stream];
"""

_MOE_WRITE_PRE_FP32 = r"""
    float sc[8];
    for (uint e = 0; e < 8; ++e) sc[e] = float(scores[e]);
    float shg = float(shared_gate[0]);
    bfloat gt = gates[stream];
"""

_MOE_WRITE_FP32 = r"""
        float routed = 0.0f;
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            routed += float(expert[e * 2048 + j]) * sc[e];
        }
        bfloat bv = bfloat(routed + float(shared[j]) * shg);
        bfloat product = bfloat(float(bv) * float(gt));
        bfloat updated = bfloat(float(hyper[base + j]) + float(product));
        written[base + j] = updated;
        h[i] = float(updated);
"""

_MOE_WRITE_NORM_T_FP32 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint t = threadgroup_position_in_grid.y;
    threadgroup float sums[16];
    uint inv_idx[8];
    float sc[8];
    #pragma unroll
    for (uint e = 0; e < 8; ++e) {
        inv_idx[e] = inv_order[t * 8 + e] * 2048;
        sc[e] = float(scores[t * 8 + e]);
    }
    float shg = float(shared_gate[t]);
    uint sh_base = t * 2048;
    bfloat bv[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint j = tid * 4 + i;
        float routed = 0.0f;
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            routed += float(expert[inv_idx[e] + j]) * sc[e];
        }
        bv[i] = bfloat(routed + float(shared[sh_base + j]) * shg);
    }
    for (uint stream = 0; stream < 4; ++stream) {
        uint base = (t * 4 + stream) * 2048;
        uint wbase = stream * 2048;
        bfloat gt = gates[t * 4 + stream];
        float ss = 0.0f, h[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint j = tid * 4 + i;
            bfloat product = bfloat(float(bv[i]) * float(gt));
            bfloat updated = bfloat(float(hyper[base + j]) + float(product));
            written[base + j] = updated;
            h[i] = float(updated);
            ss += h[i] * h[i];
        }
        ss = simd_sum(ss);
        if (thread_index_in_simdgroup == 0)
            sums[simdgroup_index_in_threadgroup] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = simd_sum(tid % 32 < 16 ? sums[tid % 32] : 0.0f);
        float inv = metal::precise::rsqrt(ss * (1.0f / 2048.0f) + as_type<float>(uint(EPS_BITS)));
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint j = tid * 4 + i;
            normed[base + j] = bfloat(h[i] * inv * (1.0f + float(norm_w[wbase + j])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_MOE_WRITE_ONLY_T_FP32 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint t = threadgroup_position_in_grid.y;
    uint inv_idx[8];
    float sc[8];
    #pragma unroll
    for (uint e = 0; e < 8; ++e) {
        inv_idx[e] = inv_order[t * 8 + e] * 2048;
        sc[e] = float(scores[t * 8 + e]);
    }
    float shg = float(shared_gate[t]);
    uint sh_base = t * 2048;
    bfloat bv[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint j = tid * 4 + i;
        float routed = 0.0f;
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            routed += float(expert[inv_idx[e] + j]) * sc[e];
        }
        bv[i] = bfloat(routed + float(shared[sh_base + j]) * shg);
    }
    for (uint stream = 0; stream < 4; ++stream) {
        uint base = (t * 4 + stream) * 2048;
        bfloat gt = gates[t * 4 + stream];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint j = tid * 4 + i;
            bfloat product = bfloat(float(bv[i]) * float(gt));
            written[base + j] = bfloat(float(hyper[base + j]) + float(product));
        }
    }
"""

_MOE_GATE_LOGITS_FP32 = r"""
    constexpr uint BM = 8u;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint tg_x = threadgroup_position_in_grid.x;
    uint tg_y = threadgroup_position_in_grid.y;
    uint M = uint(x_shape[0]);
    uint row0 = tg_y * BM;
    if (row0 >= M) return;
    uint rmax = metal::min(BM, M - row0);
    uint e = tg_x * 8u + sg;

    threadgroup float x_sh[BM * 256u];
    float acc[BM];
    #pragma unroll
    for (uint r = 0; r < BM; ++r) acc[r] = 0.0f;

    const device bfloat* w_row = gate_w + size_t(e) * 2048u;
    for (uint block = 0; block < 2048u; block += 256u) {
        for (uint r = 0; r < rmax; ++r) {
            x_sh[r * 256u + tid] = float(x[size_t(row0 + r) * 2048u + block + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device bfloat4* w4 = (const device bfloat4*)(w_row + block + lane * 8u);
        float4 wf0 = float4(w4[0]);
        float4 wf1 = float4(w4[1]);
        for (uint r = 0; r < rmax; ++r) {
            const threadgroup float* xr = x_sh + r * 256u + lane * 8u;
            float4 xf0 = float4(xr[0], xr[1], xr[2], xr[3]);
            float4 xf1 = float4(xr[4], xr[5], xr[6], xr[7]);
            acc[r] += dot(xf0, wf0) + dot(xf1, wf1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < rmax; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0u) {
            logits[size_t(row0 + r) * 256u + e] = s;
        }
    }
"""

_MOE_ROUTE_FP32 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint m = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    threadgroup float sh_max[8];
    threadgroup float sh_sum[8];
    threadgroup float sh_sg[8];
    threadgroup float cand_val[64];
    threadgroup uint  cand_idx[64];

    const device bfloat4* x4 = (const device bfloat4*)(x + size_t(m) * 2048u);
    const device bfloat4* w4 = (const device bfloat4*)sg_w;
    uint vbase = tid * 2;
    float sg_dot = dot(float4(x4[vbase]), float4(w4[vbase]))
                 + dot(float4(x4[vbase + 1]), float4(w4[vbase + 1]));
    sg_dot = simd_sum(sg_dot);

    float lg = float(logits[size_t(m) * 256u + tid]);
    float smax = simd_max(lg);
    if (lane == 0) {
        sh_max[sg] = smax;
        sh_sg[sg] = sg_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmax = sh_max[0];
    float g_sg = sh_sg[0];
    #pragma unroll
    for (uint i = 1; i < 8; ++i) {
        gmax = metal::max(gmax, sh_max[i]);
        g_sg += sh_sg[i];
    }
    if (tid == 0) {
        stats[size_t(m) * 9u + 8u] = sigmoid_abs(g_sg, false);
    }

    float ex = metal::precise::exp(lg - gmax);
    float ssum = simd_sum(ex);
    if (lane == 0) sh_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gsum = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]
               + sh_sum[4] + sh_sum[5] + sh_sum[6] + sh_sum[7];
    float p = ex / gsum;

    bool active = true;
    for (uint k = 0; k < 8; ++k) {
        float cur = active ? p : -1.0f;
        float vmax = simd_max(cur);
        uint cand = (cur == vmax) ? tid : 0u;
        uint best_tid = simd_max(cand);
        if (lane == 0) {
            cand_val[sg * 8 + k] = vmax;
            cand_idx[sg * 8 + k] = best_tid;
        }
        if (tid == best_tid) active = false;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v0 = cand_val[lane];
        uint  i0 = cand_idx[lane];
        float v1 = cand_val[lane + 32];
        uint  i1 = cand_idx[lane + 32];
        float top_v[8];
        uint  top_i[8];
        for (uint k = 0; k < 8; ++k) {
            bool pick1 = (v1 > v0) || (v1 == v0 && i1 > i0);
            float cur_v = pick1 ? v1 : v0;
            uint  cur_i = pick1 ? i1 : i0;
            float vmax = simd_max(cur_v);
            uint cand_t = (cur_v == vmax) ? cur_i : 0u;
            uint winner = simd_max(cand_t);
            top_v[k] = vmax;
            top_i[k] = winner;
            if (v0 >= 0.0f && i0 == winner) v0 = -1.0f;
            else if (v1 >= 0.0f && i1 == winner) v1 = -1.0f;
        }
        if (lane < 8) {
            float denom = top_v[0] + top_v[1] + top_v[2] + top_v[3]
                        + top_v[4] + top_v[5] + top_v[6] + top_v[7];
            indices[size_t(m) * 8u + lane] = top_i[lane];
            stats[size_t(m) * 9u + lane] = top_v[lane] / denom;
        }
    }
"""

_HC_NORM = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint stream = threadgroup_position_in_grid.y;
    uint t = threadgroup_position_in_grid.z;
    uint base = (t * 4 + stream) * 2048;
    uint wbase = stream * 2048;
    threadgroup float sums[16];
    // PRE_LOOP
    float ss = 0.0f, h[4];
    for (uint i = 0; i < 4; ++i) {
        uint j = tid * 4 + i;
        h[i] = float(hyper[base + j]);
        ss += h[i] * h[i];
    }
    ss = simd_sum(ss);
    if (thread_index_in_simdgroup == 0)
        sums[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = simd_sum(tid % 32 < 16 ? sums[tid % 32] : 0.0f);
    float inv = metal::precise::rsqrt(ss * (1.0f / 2048.0f) + as_type<float>(uint(EPS_BITS)));
    for (uint i = 0; i < 4; ++i) {
        uint j = tid * 4 + i;
        normed[base + j] = bfloat(h[i] * inv * (1.0f + float(norm_w[wbase + j])));
    }
"""

_HC_WRITE = r"""
        bfloat product = bfloat(float(branch[t * 2048 + j]) * float(gates[t * 4 + stream]));
        bfloat updated = bfloat(float(hyper[base + j]) + float(product));
        written[base + j] = updated;
        h[i] = float(updated);
"""

_HC_READ_T = r"""
    uint j = thread_position_in_grid.x;
    uint t = threadgroup_position_in_grid.y;
    uint tbase = t * 8192 + j;
    bfloat total = bfloat(0.0f);
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        uint idx = tbase + s * 2048;
        bfloat sig = bfloat(sigmoid_abs(float(up[idx]), true));
        bfloat prod = bfloat(float(sig) * float(normed[idx]));
        total = bfloat(float(total) + float(prod));
    }
    mixed[t * 2048 + j] = bfloat(float(total) * 0.25f);
"""

_HC_WRITE_NORM_T = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint t = threadgroup_position_in_grid.y;
    threadgroup float sums[16];
    uint bbase = t * 2048 + tid * 4;
    bfloat bv[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) bv[i] = branch[bbase + i];
    for (uint stream = 0; stream < 4; ++stream) {
        uint base = (t * 4 + stream) * 2048;
        uint wbase = stream * 2048;
        bfloat gt = gates[t * 4 + stream];
        float ss = 0.0f, h[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint j = tid * 4 + i;
            bfloat product = bfloat(float(bv[i]) * float(gt));
            bfloat updated = bfloat(float(hyper[base + j]) + float(product));
            written[base + j] = updated;
            h[i] = float(updated);
            ss += h[i] * h[i];
        }
        ss = simd_sum(ss);
        if (thread_index_in_simdgroup == 0)
            sums[simdgroup_index_in_threadgroup] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = simd_sum(tid % 32 < 16 ? sums[tid % 32] : 0.0f);
        float inv = metal::precise::rsqrt(ss * (1.0f / 2048.0f) + as_type<float>(uint(EPS_BITS)));
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint j = tid * 4 + i;
            normed[base + j] = bfloat(h[i] * inv * (1.0f + float(norm_w[wbase + j])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_MOE_WRITE_NORM_T = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint t = threadgroup_position_in_grid.y;
    threadgroup float sums[16];
    uint inv_idx[8];
    bfloat sc[8];
    #pragma unroll
    for (uint e = 0; e < 8; ++e) {
        inv_idx[e] = inv_order[t * 8 + e] * 2048;
        sc[e] = scores[t * 8 + e];
    }
    bfloat shg = shared_gate[t];
    uint sh_base = t * 2048;
    bfloat bv[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint j = tid * 4 + i;
        bfloat routed = bfloat(0.0f);
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            bfloat product = bfloat(float(expert[inv_idx[e] + j]) * float(sc[e]));
            routed = bfloat(float(routed) + float(product));
        }
        bfloat sh = bfloat(float(shared[sh_base + j]) * float(shg));
        bv[i] = bfloat(float(routed) + float(sh));
    }
    for (uint stream = 0; stream < 4; ++stream) {
        uint base = (t * 4 + stream) * 2048;
        uint wbase = stream * 2048;
        bfloat gt = gates[t * 4 + stream];
        float ss = 0.0f, h[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint j = tid * 4 + i;
            bfloat product = bfloat(float(bv[i]) * float(gt));
            bfloat updated = bfloat(float(hyper[base + j]) + float(product));
            written[base + j] = updated;
            h[i] = float(updated);
            ss += h[i] * h[i];
        }
        ss = simd_sum(ss);
        if (thread_index_in_simdgroup == 0)
            sums[simdgroup_index_in_threadgroup] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss = simd_sum(tid % 32 < 16 ? sums[tid % 32] : 0.0f);
        float inv = metal::precise::rsqrt(ss * (1.0f / 2048.0f) + as_type<float>(uint(EPS_BITS)));
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint j = tid * 4 + i;
            normed[base + j] = bfloat(h[i] * inv * (1.0f + float(norm_w[wbase + j])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_MOE_WRITE_ONLY_T = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint t = threadgroup_position_in_grid.y;
    uint inv_idx[8];
    bfloat sc[8];
    #pragma unroll
    for (uint e = 0; e < 8; ++e) {
        inv_idx[e] = inv_order[t * 8 + e] * 2048;
        sc[e] = scores[t * 8 + e];
    }
    bfloat shg = shared_gate[t];
    uint sh_base = t * 2048;
    bfloat bv[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint j = tid * 4 + i;
        bfloat routed = bfloat(0.0f);
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            bfloat product = bfloat(float(expert[inv_idx[e] + j]) * float(sc[e]));
            routed = bfloat(float(routed) + float(product));
        }
        bfloat sh = bfloat(float(shared[sh_base + j]) * float(shg));
        bv[i] = bfloat(float(routed) + float(sh));
    }
    #pragma unroll
    for (uint stream = 0; stream < 4; ++stream) {
        uint base = (t * 4 + stream) * 2048;
        bfloat gt = gates[t * 4 + stream];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint j = tid * 4 + i;
            bfloat product = bfloat(float(bv[i]) * float(gt));
            written[base + j] = bfloat(float(hyper[base + j]) + float(product));
        }
    }
"""

_MOE_WRITE = r"""
        bfloat routed = bfloat(0.0f);
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            bfloat product = bfloat(float(expert[e * 2048 + j]) * float(sc[e]));
            routed = bfloat(float(routed) + float(product));
        }
        bfloat sh = bfloat(float(shared[j]) * float(shg));
        bfloat branch_value = bfloat(float(routed) + float(sh));
        bfloat product = bfloat(float(branch_value) * float(gt));
        bfloat updated = bfloat(float(hyper[base + j]) + float(product));
        written[base + j] = updated;
        h[i] = float(updated);
"""

_HC_DOWN = r"""
    const uint row = thread_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint D = 8192, NG = 128;
    const device uchar* wr = (const device uchar*)weight + row * D;
    const device bfloat* sr = scales + row * NG;
    const device bfloat* br = biases + row * NG;
    uint g_in_256 = lane >> 3;
    uint l_off = lane * 8;
    float dot = 0.0f;
    for (uint block = 0; block < D; block += 256) {
        uint first = block + l_off;
        const device bfloat4* xp = (const device bfloat4*)(normed + first);
        const device uchar4* wp = (const device uchar4*)(wr + first);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        uchar4 w0 = wp[0];
        uchar4 w1 = wp[1];
        float xv[8] = {
            float(x0.x), float(x0.y), float(x0.z), float(x0.w),
            float(x1.x), float(x1.y), float(x1.z), float(x1.w)
        };
        float wv[8] = {
            float(w0.x), float(w0.y), float(w0.z), float(w0.w),
            float(w1.x), float(w1.y), float(w1.z), float(w1.w)
        };
        float sx = 0.0f, sq = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            sx += xv[i];
            sq += xv[i] * wv[i];
        }
        uint gi = (block >> 6) + g_in_256;
        dot += float(sr[gi]) * sq + sx * float(br[gi]);
    }
    dot = simd_sum(dot);
    if (lane == 0) {
        bfloat q = bfloat(float(bfloat(dot)) * 0.25f);
        bfloat sig = bfloat(sigmoid_abs(float(q), true));
        if (row < 256) low[row] = bfloat(float(q) * float(sig));
        else inject[row - 256] = bfloat(2.0f * float(sig));
    }
"""

_HC_UP = r"""
    constexpr uint H = 2048, D = 256;
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threadgroup_position_in_grid.y;
    threadgroup float low_sh[256];
    low_sh[tid] = float(low[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint j = tg * 32 + (tid >> 3);
    uint l8 = tid & 7u;
    uint g64 = l8 >> 1;
    const threadgroup float* xp = low_sh + l8 * 32;
    float sx[4];
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        const threadgroup float* cp = xp + c * 8;
        float s = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) s += cp[i];
        sx[c] = s;
    }

    bfloat total = bfloat(0.0f);
    for (uint s = 0; s < 4; ++s) {
        uint row = s * H + j;
        const device uchar4* w4 = (const device uchar4*)((const device uchar*)weight + row * D + l8 * 32);
        uint idx = row * 4 + g64;
        float sc = float(scales[idx]);
        float bi = float(biases[idx]);
        float t[4];
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            uchar4 w0 = w4[c * 2];
            uchar4 w1 = w4[c * 2 + 1];
            const threadgroup float* cp = xp + c * 8;
            float sq = 0.0f;
            sq += cp[0] * float(w0.x);
            sq += cp[1] * float(w0.y);
            sq += cp[2] * float(w0.z);
            sq += cp[3] * float(w0.w);
            sq += cp[4] * float(w1.x);
            sq += cp[5] * float(w1.y);
            sq += cp[6] * float(w1.z);
            sq += cp[7] * float(w1.w);
            t[c] = sc * sq + sx[c] * bi;
        }
        float part = (t[0] + t[1]) + (t[2] + t[3]);
        part += simd_shuffle_xor(part, 1);
        part += simd_shuffle_xor(part, 2);
        part += simd_shuffle_xor(part, 4);
        if (l8 == 0) {
            bfloat sig = bfloat(sigmoid_abs(float(bfloat(part)), true));
            bfloat prod = bfloat(float(sig) * float(normed[row]));
            total = bfloat(float(total) + float(prod));
        }
    }
    if (l8 == 0) mixed[j] = bfloat(float(total) * 0.25f);
"""

_GDN_RMS = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint first = (threadgroup_position_in_grid.y * 32 + threadgroup_position_in_grid.x) * 128 + lane * 4;
    float v[4], ss = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        v[i] = float(y[first + i]);
        ss += v[i] * v[i];
    }
    float inv = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + as_type<float>(uint(EPS_BITS)));
    for (uint i = 0; i < 4; ++i) {
        uint j = first + i;
        bfloat n = bfloat(float(bfloat(v[i] * inv)) * float(w[j % 128]));
        out[j] = bfloat(float(n) * sigmoid_abs(float(z[j]), false));
    }
"""


_MOE_ROUTE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    threadgroup float sh_max[8];
    threadgroup float sh_sum[8];
    threadgroup float sh_sg[8];
    threadgroup float cand_val[64];
    threadgroup uint  cand_idx[64];

    const device bfloat4* x4 = (const device bfloat4*)x;
    const device bfloat4* w4 = (const device bfloat4*)sg_w;
    uint vbase = tid * 2;
    float sg_dot = dot(float4(x4[vbase]), float4(w4[vbase]))
                 + dot(float4(x4[vbase + 1]), float4(w4[vbase + 1]));
    sg_dot = simd_sum(sg_dot);

    float lg = float(logits[tid]);
    float smax = simd_max(lg);
    if (lane == 0) {
        sh_max[sg] = smax;
        sh_sg[sg] = sg_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gmax = sh_max[0];
    float g_sg = sh_sg[0];
    #pragma unroll
    for (uint i = 1; i < 8; ++i) {
        gmax = metal::max(gmax, sh_max[i]);
        g_sg += sh_sg[i];
    }
    if (tid == 0) {
        shared_gate[0] = bfloat(sigmoid_abs(float(bfloat(g_sg)), true));
    }

    float ex = metal::precise::exp(lg - gmax);
    float ssum = simd_sum(ex);
    if (lane == 0) sh_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gsum = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]
               + sh_sum[4] + sh_sum[5] + sh_sum[6] + sh_sum[7];
    float p = float(bfloat(ex / gsum));

    bool active = true;
    for (uint k = 0; k < 8; ++k) {
        float cur = active ? p : -1.0f;
        float vmax = simd_max(cur);
        uint cand = (cur == vmax) ? tid : 0u;
        uint best_tid = simd_max(cand);
        if (lane == 0) {
            cand_val[sg * 8 + k] = vmax;
            cand_idx[sg * 8 + k] = best_tid;
        }
        if (tid == best_tid) active = false;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v0 = cand_val[lane];
        uint  i0 = cand_idx[lane];
        float v1 = cand_val[lane + 32];
        uint  i1 = cand_idx[lane + 32];
        float top_v[8];
        uint  top_i[8];
        for (uint k = 0; k < 8; ++k) {
            bool pick1 = (v1 > v0) || (v1 == v0 && i1 > i0);
            float cur_v = pick1 ? v1 : v0;
            uint  cur_i = pick1 ? i1 : i0;
            float vmax = simd_max(cur_v);
            uint cand_t = (cur_v == vmax) ? cur_i : 0u;
            uint winner = simd_max(cand_t);
            top_v[k] = vmax;
            top_i[k] = winner;
            if (v0 >= 0.0f && i0 == winner) v0 = -1.0f;
            else if (v1 >= 0.0f && i1 == winner) v1 = -1.0f;
        }
        if (lane < 8) {
            bfloat denom = bfloat(
                top_v[0] + top_v[1] + top_v[2] + top_v[3]
              + top_v[4] + top_v[5] + top_v[6] + top_v[7]
            );
            indices[lane] = top_i[lane];
            scores[lane] = bfloat(top_v[lane] / float(denom));
        }
    }
"""

_QSA_PREP = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint h = threadgroup_position_in_grid.y;
    uint t = threadgroup_position_in_grid.z;
    uint T = uint(q_gate_shape[1]);
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    threadgroup float sums[2];
    threadgroup bfloat sh[64];

    bool is_q = h < 16;
    const device bfloat* src = is_q
        ? (q_gate + (t * 16 + h) * 512)
        : (k_raw + (t * 2 + (h - 16)) * 256);
    const device float* sc = is_q ? q_scale : k_scale;
    device bfloat* dst = is_q
        ? (q_out + (h * T + t) * 256)
        : (k_out + (t * 2 + (h - 16)) * 256);

    float v[4], ss = 0.0f;
    uint j0 = tid * 4;
    for (uint i = 0; i < 4; ++i) {
        v[i] = float(src[j0 + i]);
        ss += v[i] * v[i];
    }
    ss = simd_sum(ss);
    if (lane == 0) sums[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = metal::precise::rsqrt(
        (sums[0] + sums[1]) * (1.0f / 256.0f) + as_type<float>(uint(EPS_BITS))
    );
    for (uint i = 0; i < 4; ++i) {
        bfloat n = bfloat(v[i] * inv * sc[j0 + i]);
        if (tid < 16) {
            sh[j0 + i] = n;
        } else {
            dst[j0 + i] = n;
        }
    }
    if (is_q) {
        const device bfloat4* g_src = (const device bfloat4*)(q_gate + (t * 16 + h) * 512 + 256);
        device bfloat4* g_dst = (device bfloat4*)(gate_out + (t * 16 + h) * 256);
        g_dst[tid] = g_src[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32) {
        float angle = float(pos_arr[t]) * inv_freq[tid];
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        float a = float(sh[tid]);
        float z = float(sh[tid + 32]);
        dst[tid] = bfloat(a * c - z * s);
        dst[tid + 32] = bfloat(z * c + a * s);
    }
"""

_QSA_BUILD_MASK = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint bt = threadgroup_position_in_grid.y;
    uint T = uint(blocks_shape[1]);
    uint topk = uint(blocks_shape[2]);
    uint klen = params[0];
    uint ratio = params[1];
    uint b = bt / T;
    uint pad = uint(padding[padding_shape[0] == 1 ? 0 : b]);
    uint end = uint(ends[bt]);
    uint comp = uint(complete[bt]);
    threadgroup uchar row_mask[8192];
    for (uint k = tid; k < klen; k += 256) {
        row_mask[k] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    size_t blk_base = size_t(bt) * size_t(topk);
    for (uint i = tid; i < topk; i += 256) {
        int blk = blocks[blk_base + i];
        if (blk >= 0) {
            uint start = pad + uint(blk) * ratio;
            for (uint r = 0; r < ratio; ++r) {
                uint pos = start + r;
                if (pos < klen) row_mask[pos] = 1;
            }
        }
    }
    uint tail_start = pad + comp * ratio;
    if (tid + 1 < ratio) {
        uint pos = tail_start + tid;
        if (pos < end && pos < klen) row_mask[pos] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    size_t out_base = size_t(bt) * size_t(klen);
    for (uint k = tid; k < klen; k += 256) {
        out[out_base + k] = (row_mask[k] != 0);
    }
"""

_QSA_GATE = r"""
    uint base = thread_position_in_grid.x * 4;
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        uint idx = base + k;
        out[idx] = bfloat(float(attn_out[idx]) * float(bfloat(sigmoid_abs(float(gate[idx]), true))));
    }
"""


@lru_cache(maxsize=None)
def _kernel(name):
    norm_point = "        h[i] = float(hyper[base + j]);"
    specs = {
        "hc_norm": (["hyper", "norm_w"], ["normed"], _HC_NORM),
        "hc_write_norm": (
            ["hyper", "norm_w", "branch", "gates"],
            ["normed", "written"],
            _HC_NORM.replace(norm_point, _HC_WRITE),
        ),
        "moe_write_norm": (
            ["hyper", "norm_w", "expert", "scores", "shared", "shared_gate", "gates"],
            ["normed", "written"],
            _HC_NORM.replace("    // PRE_LOOP", _MOE_WRITE_PRE).replace(
                norm_point, _MOE_WRITE
            ),
        ),
        "moe_write_norm_fp32": (
            ["hyper", "norm_w", "expert", "scores", "shared", "shared_gate", "gates"],
            ["normed", "written"],
            _HC_NORM.replace("    // PRE_LOOP", _MOE_WRITE_PRE_FP32).replace(
                norm_point, _MOE_WRITE_FP32
            ),
        ),
        "moe_gate_logits_fp32": (
            ["x", "gate_w"],
            ["logits"],
            _MOE_GATE_LOGITS_FP32,
        ),
        "moe_route_fp32": (
            ["logits", "x", "sg_w"],
            ["indices", "stats"],
            _MOE_ROUTE_FP32,
        ),
        "moe_write_norm_t_fp32": (
            [
                "hyper",
                "norm_w",
                "expert",
                "inv_order",
                "scores",
                "shared",
                "shared_gate",
                "gates",
            ],
            ["normed", "written"],
            _MOE_WRITE_NORM_T_FP32,
        ),
        "moe_write_only_t_fp32": (
            [
                "hyper",
                "expert",
                "inv_order",
                "scores",
                "shared",
                "shared_gate",
                "gates",
            ],
            ["written"],
            _MOE_WRITE_ONLY_T_FP32,
        ),
        "hc_down_inject": (
            ["normed", "weight", "scales", "biases"],
            ["low", "inject"],
            _HC_DOWN,
        ),
        "hc_up_mix": (
            ["normed", "low", "weight", "scales", "biases"],
            ["mixed"],
            _HC_UP,
        ),
        "gdn_rms_gate": (["y", "z", "w"], ["out"], _GDN_RMS),
        "moe_route": (
            ["logits", "x", "sg_w"],
            ["indices", "scores", "shared_gate"],
            _MOE_ROUTE,
        ),
        "qsa_prep": (
            ["q_gate", "k_raw", "q_scale", "k_scale", "inv_freq", "pos_arr"],
            ["q_out", "gate_out", "k_out"],
            _QSA_PREP,
        ),
        "qsa_gate": (["attn_out", "gate"], ["out"], _QSA_GATE),
        "hc_read_t": (["up", "normed"], ["mixed"], _HC_READ_T),
        "hc_write_norm_t": (
            ["hyper", "norm_w", "branch", "gates"],
            ["normed", "written"],
            _HC_WRITE_NORM_T,
        ),
        "moe_write_norm_t": (
            [
                "hyper",
                "norm_w",
                "expert",
                "inv_order",
                "scores",
                "shared",
                "shared_gate",
                "gates",
            ],
            ["normed", "written"],
            _MOE_WRITE_NORM_T,
        ),
        "moe_write_only_t": (
            [
                "hyper",
                "expert",
                "inv_order",
                "scores",
                "shared",
                "shared_gate",
                "gates",
            ],
            ["written"],
            _MOE_WRITE_ONLY_T,
        ),
        "qsa_build_mask": (
            ["blocks", "complete", "ends", "padding", "params"],
            ["out"],
            _QSA_BUILD_MASK,
        ),
    }
    inputs, outputs, source = specs[name]
    return mx.fast.metal_kernel(
        name=f"qwen4_b1_{name}",
        input_names=inputs,
        output_names=outputs,
        header=_SIGMOID,
        source=source,
    )


@lru_cache(maxsize=None)
def _eps_template(eps):
    if eps is None:
        return ()
    return (("EPS_BITS", struct.unpack("I", struct.pack("f", eps))[0]),)


def run(name, inputs, shapes, grid, group, *, eps=None, dtypes=None):
    # MLX Metal templates accept types, integers, and booleans. Pass epsilon
    # as its IEEE single-precision bits, then restore it in the kernel.
    return _kernel(name)(
        inputs=inputs,
        template=_eps_template(eps),
        grid=grid,
        threadgroup=group,
        output_shapes=shapes,
        output_dtypes=[mx.bfloat16] * len(shapes) if dtypes is None else dtypes,
    )


def hc_norm(h, norm):
    t = h.shape[0] * h.shape[1]
    return run(
        "hc_norm", [h, norm.weight], [h.shape], (512, 4, t), (512, 1, 1), eps=norm.eps
    )[0]


def hc_read_prefill(up, normed):
    t = normed.shape[0] * normed.shape[1]
    return run(
        "hc_read_t",
        [up, normed],
        [(*normed.shape[:-1], 2048)],
        (2048, t, 1),
        (256, 1, 1),
    )[0]


def hc_write_norm(h, branch, gates, norm):
    t = h.shape[0] * h.shape[1]
    if t > 1:
        normed, written = run(
            "hc_write_norm_t",
            [h, norm.weight, branch, gates],
            [h.shape, h.shape],
            (512, t, 1),
            (512, 1, 1),
            eps=norm.eps,
        )
        return written, normed
    normed, written = run(
        "hc_write_norm",
        [h, norm.weight, branch, gates],
        [h.shape, h.shape],
        (512, 4, 1),
        (512, 1, 1),
        eps=norm.eps,
    )
    return written, normed


def moe_write_norm_prefill(
    h, expert_sorted, inv_order, scores, shared, shared_gate, gates, norm
):
    t = h.shape[0] * h.shape[1]
    if norm is None:
        written = run(
            "moe_write_only_t",
            [h, expert_sorted, inv_order, scores, shared, shared_gate, gates],
            [h.shape],
            (512, t, 1),
            (512, 1, 1),
        )[0]
        return written, None
    normed, written = run(
        "moe_write_norm_t",
        [h, norm.weight, expert_sorted, inv_order, scores, shared, shared_gate, gates],
        [h.shape, h.shape],
        (512, t, 1),
        (512, 1, 1),
        eps=norm.eps,
    )
    return written, normed


def moe_write_norm_prefill_fp32(
    h, expert_sorted, inv_order, scores, shared, shared_gate, gates, norm
):
    t = h.shape[0] * h.shape[1]
    if norm is None:
        written = run(
            "moe_write_only_t_fp32",
            [h, expert_sorted, inv_order, scores, shared, shared_gate, gates],
            [h.shape],
            (512, t, 1),
            (512, 1, 1),
        )[0]
        return written, None
    normed, written = run(
        "moe_write_norm_t_fp32",
        [h, norm.weight, expert_sorted, inv_order, scores, shared, shared_gate, gates],
        [h.shape, h.shape],
        (512, t, 1),
        (512, 1, 1),
        eps=norm.eps,
    )
    return written, normed


def moe_write_norm_fp32(h, expert, scores, shared, shared_gate, gates, norm):
    normed, written = run(
        "moe_write_norm_fp32",
        [h, norm.weight, expert, scores, shared, shared_gate, gates],
        [h.shape, h.shape],
        (512, 4, 1),
        (512, 1, 1),
        eps=norm.eps,
    )
    return written, normed


def moe_write_norm(h, expert, scores, shared, shared_gate, gates, norm):
    normed, written = run(
        "moe_write_norm",
        [h, norm.weight, expert, scores, shared, shared_gate, gates],
        [h.shape, h.shape],
        (512, 4, 1),
        (512, 1, 1),
        eps=norm.eps,
    )
    return written, normed


def _weights(linear):
    return [linear.weight, linear.scales, linear.biases]


def _is_q8(linear):
    return (
        isinstance(linear, nn.QuantizedLinear)
        and linear.mode == "affine"
        and linear.group_size == 64
        and linear.bits == 8
        and linear.scales.dtype == mx.bfloat16
        and linear.get("bias") is None
    )


def supports_hc(hc):
    packed = hc._packed
    return (
        packed is not None
        and len(packed) == 1
        and len(packed[0].buckets) == 1
        and packed[0].names == (("down", "inject") if hc.use_combine else ("down",))
        and _is_q8(packed[0].buckets[0])
        and _is_q8(hc.input_mix_weight_up)
    )


def hc_mix(hc, normed):
    down = hc._packed[0].buckets[0]
    rows = down.weight.shape[0]
    low, inject = run(
        "hc_down_inject",
        [normed, *_weights(down)],
        [(1, 1, 256), (1, 1, 4)],
        (32, rows, 1),
        (32, 1, 1),
    )
    mixed = run(
        "hc_up_mix",
        [normed, low, *_weights(hc.input_mix_weight_up)],
        [(1, 1, 2048)],
        (256, 64, 1),
        (256, 1, 1),
    )[0]
    return mixed, inject


def gdn_rms_gate(y, z, norm):
    bt = y.shape[0] * y.shape[1]
    return run(
        "gdn_rms_gate",
        [y, z, norm.weight],
        [y.shape],
        (32 * 32, bt, 1),
        (32, 1, 1),
        eps=norm.eps,
    )[0]


def moe_route_b1(logits, x, sg_weight):
    return run(
        "moe_route",
        [logits, x, sg_weight],
        [(1, 8), (1, 8), (1, 1)],
        (256, 1, 1),
        (256, 1, 1),
        dtypes=[mx.uint32, mx.bfloat16, mx.bfloat16],
    )


def moe_gate_logits_fp32(x, gate_weight):
    """Row-independent BF16->FP32 MoE router logits (`0.0` ULP `B=1` vs `B>=1` invariance)."""
    x_c = mx.contiguous(x)
    m = int(x_c.shape[0])
    ny = (m + 7) // 8
    return _kernel("moe_gate_logits_fp32")(  # guard: allow-fp32
        inputs=[x_c, mx.contiguous(gate_weight)],
        grid=(32 * 256, ny, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, 256)],
        output_dtypes=[mx.float32],
    )[0]


def moe_route_fp32(logits_f32, x, sg_weight):
    """Fused FP32 MoE router softmax + top-8 + norm + shared gate across ALL `M >= 1` (`fs-twp1`)."""
    logits_c = mx.contiguous(logits_f32)
    x_c = mx.contiguous(x)
    m = int(x_c.shape[0])
    idx, stats = _kernel("moe_route_fp32")(  # guard: allow-fp32
        inputs=[logits_c, x_c, mx.contiguous(sg_weight)],
        grid=(256, m, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, 8), (m, 9)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return idx, stats[:, :8], stats[:, 8:9]


def moe_route_b1_fp32(logits_f32, x, sg_weight):
    return moe_route_fp32(logits_f32, x, sg_weight)


def qsa_prep_b1(q_gate, k_raw, q_scale, k_scale, inv_freq, pos_arr, eps):
    t = q_gate.shape[1]
    return run(
        "qsa_prep",
        [q_gate, k_raw, q_scale, k_scale, inv_freq, pos_arr],
        [(1, 16, t, 256), (1, t, 4096), (1, t, 2, 256)],
        (64, 18, t),
        (64, 1, 1),
        eps=eps,
    )


def qsa_gate_b1(attn_out, gate):
    n4 = attn_out.size // 4
    return run(
        "qsa_gate",
        [attn_out, gate],
        [attn_out.shape],
        (n4, 1, 1),
        (min(n4, 256), 1, 1),
    )[0]


@lru_cache(maxsize=256)
def _mask_params(key_len, ratio):
    return mx.array([key_len, ratio], dtype=mx.uint32)


def qsa_build_mask(blocks, complete, ends, padding, key_len, ratio):
    b, t, _ = blocks.shape
    return run(
        "qsa_build_mask",
        [blocks, complete, ends, padding, _mask_params(key_len, ratio)],
        [(b, 1, t, key_len)],
        (256, b * t, 1),
        (256, 1, 1),
        dtypes=[mx.bool_],
    )[0]
