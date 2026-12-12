"""Nine-bit document refinement with an FP16 scale per sixteen coordinates."""

from functools import cache
import ctypes
import subprocess
import numpy as np
from . import cpu_kernels as ck
from . import _vpack_packed10 as packed


_NATIVE_MAXSIM_TILE_BYTES = 4 << 20


def encode_rows(docs):
    n, dim = docs.shape
    if dim % 16:
        raise ValueError("grouped9 requires a row width divisible by sixteen")
    high = np.empty((n, dim), np.int8)
    low = np.empty((n, dim // 8), np.uint8)
    scales = np.empty((n, dim // 16), np.float16)
    for start in range(0, n, 1024):
        sl = slice(start, start + 1024)
        groups = docs[sl].reshape(-1, dim // 16, 16)
        scale = (np.max(np.abs(groups), axis=-1) / 255).astype(np.float16)
        scales[sl] = np.where(scale > 0, scale, np.float16(1))
        values = (
            np.rint(groups / scales[sl, :, None].astype(np.float32))
            .clip(-255, 255)
            .astype(np.int16)
            .reshape(-1, dim)
        )
        high[sl] = values >> 1
        low[sl] = np.packbits(values & 1, axis=-1, bitorder="little")
    return high, low, scales


_CPP_SOURCE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
using F4 = float __attribute__((vector_size(16)));
using I4 = int32_t __attribute__((vector_size(16)));
using C4 = int8_t __attribute__((vector_size(4)));

extern "C" __attribute__((visibility("default"))) void grouped9_scores(
        const float* queries, const int32_t* ids, const int8_t* high, const uint8_t* low,
        const uint16_t* scales, int nq, int depth, int dim, int docs, int max_threads, float* out) {
    refinement_ranges(nq, depth, dim, max_threads, [&](int qb, int qe, int rb, int re) {
        for (int qi = qb; qi < qe; ++qi) {
            const float* q = queries + size_t(qi) * dim;
            for (int rank = rb; rank < re; ++rank) {
                const size_t slot = size_t(qi) * depth + rank;
                const int32_t doc = ids[slot];
                if (doc < 0 || doc >= docs) {
                    out[slot] = -INFINITY;
                    continue;
                }
                const size_t base = size_t(doc) * dim;
                F4 sum = {};
                for (int start = 0; start < dim; start += 16) {
                    F4 subtotal = {};
                    for (int off = 0; off < 16; off += 4) {
                        const int d = start + off;
                        F4 query;
                        C4 top;
                        std::memcpy(&query, q + d, sizeof(query));
                        std::memcpy(&top, high + base + d, sizeof(top));
                        const int nibble = low[(base + d) / 8] >> (off & 4);
                        const I4 bottom = I4{nibble,nibble,nibble,nibble} >> I4{0,1,2,3};
                        const I4 values = __builtin_convertvector(top, I4) * 2 + (bottom & 1);
                        subtotal += query * __builtin_convertvector(values,F4);
                    }
                    sum += subtotal * fp16_scale(scales[(base + start) / 16]);
                }
                out[slot] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
            }
        }
    });
}
"""


@cache
def _cpu_kernel(mode="portable_cpp"):
    try:
        lib = ck._compile_shared_kernel(
            "vpack_grouped9",
            ck._COMMON_RUNTIME_CPP + packed._REFINEMENT_COMMON_CPP + _CPP_SOURCE,
            mode,
            isa_info=ck.detect_cpu_isa() if mode == "avx2" else None,
            extra_flags=["-ffp-contract=off"] if mode == "avx2" else None,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if lib is None:
        return None
    fn = lib.grouped9_scores
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    fn.restype = None
    return fn


_DECODE_CPP = r"""
#include <cstddef>
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#else
#include <immintrin.h>
#endif

extern "C" void grouped9_decode_fp16(const int32_t* rows, const int8_t* high,
        const uint8_t* low, const uint16_t* scales, int count, int dim, uint16_t* output) {
    for (int i = 0; i < count; ++i) {
        const size_t base = size_t(rows[i]) * dim;
        uint16_t* out = output + size_t(i) * dim;
        for (int j = 0; j < dim; j += 8) {
            const size_t pos = base + j;
            const uint8_t bits = low[pos / 8];
            const uint16_t scale = scales[pos / 16];
#if defined(__aarch64__)
            const int8x8_t shifts = {0, -1, -2, -3, -4, -5, -6, -7};
            const uint8x8_t bottom = vand_u8(vshl_u8(vdup_n_u8(bits), shifts), vdup_n_u8(1));
            const int16x8_t values = vaddq_s16(vshll_n_s8(vld1_s8(high + pos), 1),
                                                vreinterpretq_s16_u16(vmovl_u8(bottom)));
            const float16x8_t scaled = vmulq_f16(vcvtq_f16_s16(values),
                                                  vreinterpretq_f16_u16(vdupq_n_u16(scale)));
            vst1q_u16(out + j, vreinterpretq_u16_f16(scaled));
#else
            const __m256i top = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(high + pos)));
            const __m256i shifted = _mm256_srlv_epi32(_mm256_set1_epi32(bits),
                                                       _mm256_setr_epi32(0,1,2,3,4,5,6,7));
            const __m256i values = _mm256_or_si256(_mm256_slli_epi32(top, 1),
                                                    _mm256_and_si256(shifted, _mm256_set1_epi32(1)));
            const __m256 scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(values), _mm256_set1_ps(_cvtsh_ss(scale)));
            _mm_storeu_si128((__m128i*)(out + j), _mm256_cvtps_ph(scaled, _MM_FROUND_TO_NEAREST_INT));
#endif
        }
    }
}
"""


def _linux_arm64_has_fp16():
    try:
        getauxval = ctypes.CDLL(None).getauxval
    except (AttributeError, OSError):
        return False
    getauxval.argtypes = [ctypes.c_ulong]
    getauxval.restype = ctypes.c_ulong
    # Linux arm64 AT_HWCAP and HWCAP_ASIMDHP (vector half-precision arithmetic).
    return bool(getauxval(16) & (1 << 10))


@cache
def _row_decoder_library():
    isa = ck.detect_cpu_isa()
    extra_flags = None
    if isa["machine"] in ("arm64", "aarch64"):
        mode = "neon"
        if isa["system"] == "Linux" and _linux_arm64_has_fp16():
            extra_flags = ["-march=armv8.2-a+fp16"]
        elif isa["system"] != "Darwin":
            return None
    elif isa.get("x86_avx2") and isa.get("x86_f16c") and isa.get("x86_xcr0_avx") and isa.get("x86_popcnt"):
        mode = "avx2"
    else:
        return None
    try:
        return ck._compile_shared_kernel("grouped9_decode", _DECODE_CPP, mode, isa_info=isa, extra_flags=extra_flags)
    except (OSError, subprocess.SubprocessError):
        return None


@cache
def _row_decoder():
    lib = _row_decoder_library()
    if lib is None:
        return None
    fn = lib.grouped9_decode_fp16
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    fn.restype = None
    return fn


@cache
def _metal_source(dim):
    source = f"""
        constexpr uint dim = {dim}u;
        const uint row = threadgroup_position_in_grid.y;
        const uint rank = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint depth = ids_shape[1];
        if (rank >= depth) return;
        const size_t slot = (size_t)row * depth + rank;
        const uint doc = ids[slot];
        if (doc >= uint(high_shape[0])) {{
            if (lane == 0) scores[slot] = -INFINITY;
            return;
        }}
        const size_t base = (size_t)doc * dim;
        float total = 0;
        for (uint group = lane; group < dim / 16; group += 32) {{
            const uint start = group * 16u;
            float subtotal = 0;
            for (uint j = 0; j < 2; ++j) {{
                const uint low_byte = low[(base + start) / 8 + j];
                #pragma unroll
                for (uint k = 0; k < 8; ++k) {{
                    const uint coord = start + 8u * j + k;
                    const int v = 2 * int(high[base + coord]) + int((low_byte >> k) & 1u);
                    subtotal = fma(float(q[(size_t)row * dim + coord]), float(v), subtotal);
                }}
            }}
            total = fma(subtotal, float(scales[base / 16u + group]), total);
        }}
        const float dot = simd_sum(total);
        if (lane == 0) scores[slot] = dot;
    """
    return f"grouped9_gather_d{dim}", source


@cache
def metal_kernel(dim):
    import mlx.core as mx

    name, source = _metal_source(dim)
    return mx.fast.metal_kernel(
        name=name,
        input_names=["q", "ids", "high", "low", "scales"],
        output_names=["scores"],
        source=source,
    )


class Grouped9(packed.Packed10):
    precision = "grouped9"
    section = "rerank_g9"
    suffix = "g9"
    digest_key = "grouped9Sha256"
    low_divisor = 8
    group_width = 16
    encode_planes = staticmethod(encode_rows)
    gpu_kernel = staticmethod(metal_kernel)

    @staticmethod
    def native_kernel(mode="portable_cpp"):
        return _cpu_kernel(mode)

    @staticmethod
    def scale_shape(count, dim):
        return (count, dim // 16)

    def reconstruct(self, ids):
        high, low = self.high[ids], self.low[ids]
        bits = np.unpackbits(low, axis=-1, bitorder="little")
        integers = high.astype(np.int16) * 2 + bits
        grouped = integers.reshape(*high.shape[:-1], high.shape[-1] // 16, 16)
        return (grouped * self.scales[ids, ..., None].astype(np.float32)).reshape(high.shape)

    def _decode_selected_rows(self, rows):
        """Decode candidate row IDs directly into FP16."""
        if rows.size and (rows.min() < 0 or rows.max() >= len(self.high)):
            raise IndexError("grouped9 candidate row outside the stored vectors")
        kernel = _row_decoder()
        if kernel is None:
            return self.reconstruct(rows).astype(np.float16)
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        decoded = np.empty((len(rows), self.high.shape[1]), dtype=np.float16)
        kernel(rows.ctypes.data, self.high.ctypes.data, self.low.ctypes.data, self.scales.ctypes.data,
               len(rows), decoded.shape[1], decoded.ctypes.data)
        return decoded

    def maxsim_scores(self, queries, offsets, candidates, agg="sum"):
        """Refine shortlisted documents with bounded row decoding, including long documents."""
        single = queries.ndim == 2
        batch = queries[None, :, :] if single else queries
        ids = np.broadcast_to(candidates, (len(batch), candidates.shape[-1]))
        scores = np.full(ids.shape, -1e30, dtype=np.float32)
        valid = (ids >= 0) & (ids < len(offsets) - 1)
        docs = np.unique(ids[valid])
        docs = docs[offsets[docs + 1] > offsets[docs]]
        if not len(docs):
            return scores[0] if single else scores

        # Decode each shortlisted document once per batch, keeping temporary row storage bounded.
        lengths = offsets[docs + 1] - offsets[docs]
        prefix = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
        mapped = np.searchsorted(docs, ids).clip(max=len(docs) - 1)
        valid &= docs[mapped] == ids
        if batch.shape[1] == 0:
            scores[valid] = 0
            return scores[0] if single else scores

        # The SIMD unpacker writes only FP16. NumPy also expands the bit planes and FP32 scales.
        decoded_bytes = _NATIVE_MAXSIM_TILE_BYTES if _row_decoder() is not None else 1 << 20
        row_limit = max(1, decoded_bytes // (2 * self.high.shape[1]))
        start = 0
        while start < len(docs):
            end = max(start + 1, int(np.searchsorted(prefix, prefix[start] + row_limit, side="right")) - 1)
            active = valid & (mapped >= start) & (mapped < end)
            if lengths[start] > row_limit:
                # A long document spans several tiles. Reduce per query token before combining tokens.
                wanted = np.flatnonzero(active.any(axis=1))
                tokens = batch[wanted].reshape(-1, 1, batch.shape[-1])
                best = np.full(len(tokens), -1e30, dtype=np.float32)
                lo, hi = offsets[docs[start]:docs[start] + 2]
                for base in range(int(lo), int(hi), row_limit):
                    decoded = self._decode_selected_rows(np.arange(base, min(base + row_limit, hi)))
                    partial = ck.fp16_maxsim_rerank_candidates_fast(
                        tokens, decoded, np.array([0, len(decoded)]), np.array([0])
                    )
                    del decoded
                    np.maximum(best, partial[:, 0], out=best)
                reduce = {"sum": np.sum, "mean": np.mean, "max": np.max}[agg]
                combined = reduce(best.reshape(len(wanted), -1), axis=1)
                qi, rank = np.nonzero(active)
                scores[qi, rank] = combined[np.searchsorted(wanted, qi)]
            else:
                local_offsets = prefix[start:end + 1] - prefix[start]
                shifts = offsets[docs[start:end]] - local_offsets[:-1]
                rows = np.arange(local_offsets[-1]) + np.repeat(shifts, lengths[start:end])
                decoded = self._decode_selected_rows(rows)
                local_ids = np.where(active, mapped - start, -1)
                partial = ck.fp16_maxsim_rerank_candidates_fast(batch, decoded, local_offsets, local_ids, agg=agg)
                del decoded
                scores[active] = partial[active]
            start = end
        return scores[0] if single else scores

    def fallback_dot(self, query, ids):
        return np.einsum("d,rd->r", query, self.reconstruct(ids), dtype=np.float32)


PACKED_TYPES = {"packed10": packed.Packed10, "grouped9": Grouped9}
