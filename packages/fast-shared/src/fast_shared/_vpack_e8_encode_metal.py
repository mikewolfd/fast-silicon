"""Opt-in fused E8 encoding for finite, centered unit vectors on Apple GPUs."""

from functools import lru_cache

import numpy as np

from .weighted_cvp import _d8_metal_header

_EXACT_SOURCE = r"""
    constexpr uint D = DIM;
    const uint block = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint alpha = thread_position_in_grid.z;
    const size_t base = (size_t)row * D + block * 8;
    const size_t dest = (size_t)alpha * (size_t)xn_shape[0] * D + base;
    float v[8], weights[8];
#pragma unroll
    for (uint k = 0; k < 8; ++k) {
        v[k] = xn[base + k] * alphas[alpha];
        weights[k] = 1.f;
    }
    uint low[8], high[8];
    float low_distance, high_distance;
    nearest_d8_bounded_w(v, weights, (-1.75f), 3.f, exponent[0], low, low_distance);
    nearest_d8_bounded_w(v, weights, (-1.75f) + 0.5f, 3.f, exponent[0], high, high_distance);
    bool upper = high_distance < low_distance;
    uint word = uint(upper) << 15;
#pragma unroll
    for (uint k = 0; k < 8; ++k) {
        uint coord = upper ? high[k] : low[k];
        word |= (k == 7 ? coord >> 1 : coord) << (2 * k);
        selected[dest + k] = half(float(coord) + (-1.75f) + (upper ? 0.5f : 0.f));
    }
    uint p = simd_shuffle_xor(word, 1);
    if ((block & 1u) == 0)
        codes[dest / 16] = word | (p << 16);
"""

_GUARDED_SOURCE = r"""
    constexpr uint D = DIM, BLOCKS = D / 8, ITERS = (BLOCKS + 31) / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint row = thread_position_in_grid.x / 32;
    const size_t base = (size_t)row * D;
    float norm2 = norms[row];
    uint best_codes[ITERS];
    float best_error = INFINITY;
    bool ambiguous_alpha = false, ambiguous_coset = false;
    for (uint alpha = 0; alpha < uint(alphas_shape[0]); ++alpha) {
        float dot = 0, point_norm = 0;
        bool trial_tie = false;
        uint trial[ITERS];
#pragma unroll
        for (uint i = 0; i < ITERS; ++i) {
            uint block = i * 32 + lane;
            trial[i] = 0;
            if (block < BLOCKS) {
                float v[8], weights[8];
#pragma unroll
                for (uint k = 0; k < 8; ++k) {
                    v[k] = xn[base + block * 8 + k] * alphas[alpha];
                    weights[k] = 1.0f;
                }
                uint low[8], high[8];
                float low_distance, high_distance;
                nearest_d8_bounded_w(v, weights, (-1.75f), 3.0f, 2.f, low, low_distance);
                nearest_d8_bounded_w(v, weights, (-1.75f) + 0.5f, 3.0f, 2.f, high, high_distance);
                if (abs(high_distance - low_distance) < 5e-6f * (1.f + high_distance + low_distance))
                    trial_tie = true;
                bool upper = high_distance < low_distance;
                uint word = uint(upper) << 15;
#pragma unroll
                for (uint k = 0; k < 8; ++k) {
                    uint coord = upper ? high[k] : low[k];
                    float y = float(coord) + (-1.75f) + (upper ? 0.5f : 0.0f);
                    point_norm += y * y;
                    dot += src[base + block * 8 + k] * y;
                    word |= (k == 7 ? (coord >> 1) : coord) << (2 * k);
                }
                trial[i] = word;
            }
        }
        trial_tie = simd_any(trial_tie);
        ambiguous_coset |= trial_tie;
        dot = simd_sum(dot);
        point_norm = simd_sum(point_norm);
        float scale = point_norm > 1e-12f ? dot / point_norm : 0.0f;
        float stored_scale = float(half(scale));
        float err = norm2 + stored_scale * (stored_scale * point_norm - 2.0f * dot);

        if (alpha > 0 && err < best_error - 2e-5f * max(norm2, 1e-30f))
            ambiguous_alpha = trial_tie;
        if (alpha == 0)
            ambiguous_alpha = trial_tie;
        if (alpha > 0 && abs(err - best_error) <= 2e-5f * max(norm2, 1e-30f)) {
            bool different = false;
            for (uint i = 0; i < ITERS; ++i)
                different |= trial[i] != best_codes[i];
            ambiguous_alpha |= simd_any(different) || trial_tie;
        }
        if (err < best_error) {
            best_error = err;
#pragma unroll
            for (uint i = 0; i < ITERS; ++i)
                best_codes[i] = trial[i];
        }
    }
#pragma unroll
    for (uint i = 0; i < ITERS; ++i) {
        uint block = i * 32 + lane;
        uint pair = best_codes[i] | (simd_shuffle_xor(best_codes[i], 1) << 16);
        if ((block & 1) == 0 && block < BLOCKS)
            codes[(size_t)row * (D / 16) + block / 2] = pair;
    }

    for (uint i = 0; i < ITERS; ++i) {
        uint block = i * 32 + lane;
        if (block < BLOCKS) {
            uint w = best_codes[i], sum = 0;
            for (uint j = 0; j < 7; ++j)
                sum += (w >> (2 * j)) & 3;
            for (uint j = 0; j < 8; ++j) {
                uint val = (j == 7) ? (((w >> 14) & 1) * 2 + (sum & 1)) : ((w >> (2 * j)) & 3);
                selected[base + block * 8 + j] = half(float(val) - 1.75f + float((w >> 15) & 1) * .5f);
            }
        }
    }
    if (lane == 0)
        flags[row] = uint(ambiguous_alpha || ambiguous_coset);
"""


def kernel_spec(dim, *, exact):
    return dict(
        name=f"vpack_e8_{'exact' if exact else 'guarded'}_encode_d{dim}",
        header=_d8_metal_header(vpack_exact_distance=exact),
        source=(_EXACT_SOURCE if exact else _GUARDED_SOURCE).replace("DIM", str(dim)),
        input_names=["xn", "alphas", "exponent"]
        if exact
        else ["src", "xn", "norms", "alphas"],
        output_names=["codes", "selected"] if exact else ["codes", "selected", "flags"],
    )


@lru_cache(None)
def _kernel(dim, exact):
    import mlx.core as mx

    return mx.fast.metal_kernel(**kernel_spec(dim, exact=exact))


def _metadata(mx, norm, dot, point_norm, scale):
    floor = mx.maximum(1e-6 * mx.sqrt(mx.maximum(norm * point_norm, 0.0)), 1e-12)
    unbiased = mx.where(
        (norm > 1e-12) & (dot > floor),
        mx.minimum(norm / mx.maximum(dot, 1e-12), 65504.0),
        mx.clip(scale, 0.0, 65504.0),
    )
    return mx.stack(
        [
            unbiased.astype(mx.float16),
            mx.clip(-0.5 * norm, -65504.0, 0.0).astype(mx.float16),
        ],
        axis=1,
    )


def _encode_chunk(mx, x, alphas, *, exact):
    n, dim = x.shape
    norm = mx.sum(x * x, axis=1)
    xn = x / (mx.sqrt(norm / float(dim))[:, None] + 1e-12)
    if exact:
        all_codes, y = _kernel(dim, True)(
            inputs=[xn, alphas, mx.array([2.0], dtype=mx.float32)],
            output_shapes=[(len(alphas), n, dim // 16), (len(alphas), n, dim)],
            output_dtypes=[mx.uint32, mx.float16],
            grid=(dim // 8, n, len(alphas)),
            threadgroup=(min(32, dim // 8), 1, 1),
        )
    else:
        all_codes, y, flags = _kernel(dim, False)(
            inputs=[x, xn, norm, alphas],
            output_shapes=[(n, dim // 16), (n, dim), (n,)],
            output_dtypes=[mx.uint32, mx.float16, mx.uint32],
            grid=(n * 32, 1, 1),
            threadgroup=(32, 1, 1),
        )
    y = y.astype(mx.float32)
    dot = mx.sum(x * y, axis=-1)
    yn = mx.sum(y * y, axis=-1)
    scale = mx.where(yn > 1e-12, dot / mx.maximum(yn, 1e-12), 0.0)
    if exact:
        err = mx.sum(
            (x - y * scale.astype(mx.float16).astype(mx.float32)[..., None]) ** 2,
            axis=-1,
        )
        best, row = mx.argmin(err, axis=0), mx.arange(n)
        codes, dot, yn, scale = (
            value[best, row] for value in (all_codes, dot, yn, scale)
        )
    else:
        codes = all_codes
    meta = _metadata(mx, norm, dot, yn, scale)
    if exact:
        mx.eval(codes, meta)  # guard: allow-eval — expose packed CPU arrays
        return np.asarray(codes), np.asarray(meta)
    mx.eval(
        codes, meta, flags
    )  # guard: allow-eval — resolve ambiguous rows before output
    output_codes = np.array(codes)
    output_meta = np.array(meta)
    retry = np.flatnonzero(np.asarray(flags))
    if len(retry):
        ids = mx.array(retry.astype(np.int32))
        output_codes[retry], output_meta[retry] = _encode_chunk(
            mx, x[ids], alphas, exact=True
        )
    return output_codes, output_meta


def encode_chunk(mx, chunk, alphas):
    return _encode_chunk(
        mx, mx.array(chunk), mx.array(alphas, dtype=mx.float32), exact=False
    )
