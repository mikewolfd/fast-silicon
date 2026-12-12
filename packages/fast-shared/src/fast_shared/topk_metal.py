"""Bit-exact FP16-bin + FP32-key `Hist11Exact` single-launch Metal Top-K selector (`fs-pxdg`).

Replaces multi-megabyte GPU `mx.argpartition` passes on batched prefill (`T >= 64, N >= 2048`)
and large batched decode (`B >= 16, N >= 8192`) while keeping `T=1, B=1` decode untouched
(respecting Dead-End Row 58).

Design invariants:
- Single kernel launch, 1 threadgroup (256 threads) per row, zero intermediate global buffers,
  and zero host-device synchronization (preserves full lazy MLX graph construction).
- Monotonic 11-bit histogram binning (`2048` bins, 32 bins/octave at FP16 resolution in
  `[-65504, +65504]`, bin `0` for `< -65504`, bin `2047` for `> 65504` / `+inf` / `NaN`)
  paired with exact 32-bit `ord32(float)` keys for boundary selection.
- Zero-sync exact overflow handling:
  1. Constant-score boundary bin (`min_ord32 == max_ord32`, e.g. all-equal adversarial rows):
     the default kernel emits ties in Pass 2. Stable selection scans from the last index.
  2. Non-constant boundary overflow (`n_bnd > 1024` and `min_ord32 != max_ord32`, e.g. >1024
     distinct scores clustered inside one FP16 bin or `> 65504`): runs an inline exact 3-pass
     11-bit/11-bit/10-bit MSB radix narrowing over `ord32` right inside threadgroup SRAM.
- FP32 score selection handles `±inf`, `NaN`, `-0.0/+0.0` and causal `-1` padding.
  The default treats equal scores as interchangeable. Vpack requests `stable_ties`
  to retain the same document IDs as the tail of a stable ascending sort.
"""

from __future__ import annotations

from functools import lru_cache
import math

import mlx.core as mx

PREFILL_TOPK_MIN_ROWS: int = 64
PREFILL_TOPK_MIN_COLS: int = 2048
BATCHED_DECODE_TOPK_MIN_ROWS: int = 16
BATCHED_DECODE_TOPK_MIN_COLS: int = 8192

_METAL_AVAILABLE: bool | None = None


def _is_gpu_metal() -> bool:
    global _METAL_AVAILABLE
    if mx.default_device() != mx.gpu:
        return False
    if _METAL_AVAILABLE is None:
        _METAL_AVAILABLE = bool(mx.metal.is_available())
    return _METAL_AVAILABLE


def should_use_hist11_topk_metal(n_rows: int, n_cols: int, k: int) -> bool:
    """Return True when single-launch `Hist11Exact` Metal Top-K beats `mx.argpartition`."""
    r = int(n_rows)
    n = int(n_cols)
    kk = int(k)
    if kk < 1 or n <= kk or not _is_gpu_metal():
        return False
    if r >= PREFILL_TOPK_MIN_ROWS and n >= PREFILL_TOPK_MIN_COLS:
        return True
    if r >= BATCHED_DECODE_TOPK_MIN_ROWS and n >= BATCHED_DECODE_TOPK_MIN_COLS:
        return True
    return False


_HIST11_METAL_HEADER = """
#include <metal_stdlib>
using namespace metal;

inline float4 _load_f4(const device float* p) {
    return float4(*(const device packed_float4*)p);
}
inline float4 _load_f4(const constant float* p) {
    return float4(*(const constant packed_float4*)p);
}

union _Hist11TgAlias {
    atomic_uint hist[2048];
    struct {
        int idx[1024];
        uint ord[1024];
    } bnd;
};

// Bit-level IEEE-754 NaN test (safe under fast-math optimization flags).
inline bool is_nan_bits(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Order-preserving bijection from IEEE-754 float to uint32 matching MLX argpartition (NaN > +inf).
inline uint float_to_ord32(float x) {
    if (is_nan_bits(x)) return 0xFFFFFFFFu;
    uint fb = as_type<uint>(x);
    if (fb == 0x80000000u) fb = 0u;
    return (fb & 0x80000000u) ? (~fb) : (fb | 0x80000000u);
}

// Monotonic 11-bit bin (0..2047) with FP16 resolution (32 bins/octave in [-65504, +65504]).
// Strictly preserves weak order: x < y => bin11(x) <= bin11(y) for all floats.
inline uint float_to_bin11_fp16(float x) {
    if (is_nan_bits(x)) return 2047u;
    if (x > 65504.0f) return 2047u;
    if (x < -65504.0f) return 0u;
    half hv = half(x);
    ushort hb = as_type<ushort>(hv);
    if (hb == 0x8000u) hb = 0x0000u;
    ushort ord16 = (hb & 0x8000u) ? ushort(~hb) : ushort(hb | 0x8000u);
    return uint(ord16 >> 5);
}
"""


@lru_cache(maxsize=2)
def _build_hist11_fp16bin_topk_f32_kernel(*, stable_ties: bool = False):
    source = """
    constexpr uint MAX_BND = 1024u;
    const uint tid = thread_position_in_threadgroup.x;  // 0..255
    const uint sg = simdgroup_index_in_threadgroup;     // 0..7
    const uint lane = thread_index_in_simdgroup;        // 0..31
    const uint row = threadgroup_position_in_grid.y;

    const uint R = uint(scores_shape[0]);
    const uint N = uint(scores_shape[1]);
    const uint topk = uint(cfg[0]);
    if (row >= R) return;

    const int raw_comp = complete[row];
    const uint scan_lim = (raw_comp > 0) ? min(N, uint(raw_comp)) : 0u;
    device int* out_row = blocks + size_t(row) * size_t(topk);

    if (scan_lim <= topk) {
        for (uint i = tid; i < topk; i += 256u) {
            out_row[i] = (i < scan_lim) ? int(i) : -1;
        }
        return;
    }

    auto row_sc = scores + size_t(row) * size_t(N);

    // Single 8 KiB aliased SRAM buffer: Pass-1 histogram (`tg_buf.hist[2048]`),
    // aliased in Pass 2 (`fits_sram`) to `tg_buf.bnd.{idx,ord}[1024]`, or reused by
    // overflow radix passes. Total static TG SRAM: 8,192 + 32 + 28 = 8,252 B (<= 16 KiB cliff).
    threadgroup _Hist11TgAlias tg_buf;
    threadgroup uint sg_sums[8];
    threadgroup uint sh_bthresh;
    threadgroup uint sh_nstrict;
    threadgroup uint sh_nbnd;
    threadgroup atomic_uint tg_strict_cnt;
    threadgroup atomic_uint tg_bnd_cnt;
    threadgroup atomic_uint tg_bnd_min_o;
    threadgroup atomic_uint tg_bnd_max_o;

    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        atomic_store_explicit(&tg_buf.hist[i * 256u + tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: coalesced 4-byte-aligned packed_float4 scan -> FP16-resolution 2048-bin histogram in SRAM.
    const uint vec_lim = scan_lim & ~3u;
    for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
        float4 v4 = _load_f4(row_sc + base);
        atomic_fetch_add_explicit(&tg_buf.hist[float_to_bin11_fp16(v4.x)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_buf.hist[float_to_bin11_fp16(v4.y)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_buf.hist[float_to_bin11_fp16(v4.z)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_buf.hist[float_to_bin11_fp16(v4.w)], 1u, memory_order_relaxed);
    }
    if (vec_lim + tid < scan_lim) {
        atomic_fetch_add_explicit(
            &tg_buf.hist[float_to_bin11_fp16(row_sc[vec_lim + tid])],
            1u,
            memory_order_relaxed
        );
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum across 2048 bins to locate boundary bin `b_thresh`.
    uint c_loc[8];
    uint my_sum = 0u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint b = 2047u - (tid * 8u + j);
        uint v = atomic_load_explicit(&tg_buf.hist[b], memory_order_relaxed);
        c_loc[j] = v;
        my_sum += v;
    }
    uint sg_excl = simd_prefix_exclusive_sum(my_sum);
    uint sg_tot = simd_sum(my_sum);
    if (lane == 0u) sg_sums[sg] = sg_tot;
    if (tid == 0u) {
        sh_bthresh = 0u;
        sh_nstrict = 0u;
        sh_nbnd = 0u;
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_min_o, 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_max_o, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tg_off = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) tg_off += sg_sums[s];
    }
    uint run = tg_off + sg_excl;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint nxt = run + c_loc[j];
        if (run < topk && nxt >= topk) {
            sh_bthresh = 2047u - (tid * 8u + j);
            sh_nstrict = run;
            sh_nbnd = c_loc[j];
        }
        run = nxt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b_thresh = sh_bthresh;
    const uint n_strict = sh_nstrict;
    const uint n_bnd_tot = sh_nbnd;
    const uint need_bnd = (topk > n_strict) ? (topk - n_strict) : 0u;
    const bool fits_sram = (n_bnd_tot <= MAX_BND);

    // Pass 2: emit strict winners (b > b_thresh) directly to out_row and stage boundary bin
    // onto now-dead `tg_buf.bnd.{idx,ord}` (zero extra min/max cost on clean fits_sram path).
    uint loc_min_o = 0xFFFFFFFFu;
    uint loc_max_o = 0u;
    for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
        float4 v4 = _load_f4(row_sc + base);
        float vs[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint b = float_to_bin11_fp16(vs[j]);
            if (b > b_thresh) {
                uint pos = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                out_row[pos] = int(base + j);
            } else if (b == b_thresh && need_bnd > 0u) {
                uint o = float_to_ord32(vs[j]);
                if (fits_sram) {
                    uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                    if (pos < MAX_BND) {
                        tg_buf.bnd.idx[pos] = int(base + j);
                        tg_buf.bnd.ord[pos] = o;
                    }
                } else {
                    loc_min_o = min(loc_min_o, o);
                    loc_max_o = max(loc_max_o, o);
                    if (!stable_ties) {
                        uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                        if (pos < need_bnd) {
                            out_row[n_strict + pos] = int(base + j);
                        }
                    }
                }
            }
        }
    }
    if (vec_lim + tid < scan_lim) {
        uint idx = vec_lim + tid;
        float v = row_sc[idx];
        uint b = float_to_bin11_fp16(v);
        if (b > b_thresh) {
            uint pos = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
            out_row[pos] = int(idx);
        } else if (b == b_thresh && need_bnd > 0u) {
            uint o = float_to_ord32(v);
            if (fits_sram) {
                uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                if (pos < MAX_BND) {
                    tg_buf.bnd.idx[pos] = int(idx);
                    tg_buf.bnd.ord[pos] = o;
                }
            } else {
                loc_min_o = min(loc_min_o, o);
                loc_max_o = max(loc_max_o, o);
                if (!stable_ties) {
                    uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                    if (pos < need_bnd) {
                        out_row[n_strict + pos] = int(idx);
                    }
                }
            }
        }
    }
    if (!fits_sram && need_bnd > 0u) {
        uint sg_min_o = simd_min(loc_min_o);
        uint sg_max_o = simd_max(loc_max_o);
        if (lane == 0u) {
            atomic_fetch_min_explicit(&tg_bnd_min_o, sg_min_o, memory_order_relaxed);
            atomic_fetch_max_explicit(&tg_bnd_max_o, sg_max_o, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need_bnd == 0u) return;

    if (fits_sram) {
        const uint n_bnd = min(atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed), MAX_BND);
        if (n_bnd <= need_bnd) {
            for (uint i = tid; i < n_bnd; i += 256u) {
                out_row[n_strict + i] = tg_buf.bnd.idx[i];
            }
            return;
        }
        // Clean fast path (<= 32 boundary items): zero extra barriers or atomics.
        if (n_bnd <= 32u) {
            if (tid < n_bnd) {
                uint my_o = tg_buf.bnd.ord[tid];
                int my_id = tg_buf.bnd.idx[tid];
                uint rank = 0u;
                for (uint j = 0u; j < n_bnd; ++j) {
                    uint oj = tg_buf.bnd.ord[j];
                    if (oj > my_o || (oj == my_o && (stable_ties ? tg_buf.bnd.idx[j] > my_id : tg_buf.bnd.idx[j] < my_id))) {
                        rank += 1u;
                    }
                }
                if (rank < need_bnd) {
                    out_row[n_strict + rank] = my_id;
                }
            }
            return;
        }
        // Clustered SRAM boundary (33 <= n_bnd <= 1024): check constant-tie in O(n_bnd / 256) first.
        uint bmin = 0xFFFFFFFFu;
        uint bmax = 0u;
        for (uint i = tid; i < n_bnd; i += 256u) {
            uint oi = tg_buf.bnd.ord[i];
            bmin = min(bmin, oi);
            bmax = max(bmax, oi);
        }
        uint smin = simd_min(bmin);
        uint smax = simd_max(bmax);
        if (lane == 0u) {
            atomic_fetch_min_explicit(&tg_bnd_min_o, smin, memory_order_relaxed);
            atomic_fetch_max_explicit(&tg_bnd_max_o, smax, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!stable_ties && atomic_load_explicit(&tg_bnd_min_o, memory_order_relaxed)
            == atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed)) {
            for (uint i = tid; i < need_bnd; i += 256u) {
                out_row[n_strict + i] = tg_buf.bnd.idx[i];
            }
            return;
        }
        // In-place TG-SRAM bitonic sort over padded power-of-2 P <= 1024 (O(n log^2 n / 256)).
        const uint P = 1u << (32u - clz(n_bnd - 1u));
        for (uint i = n_bnd + tid; i < P; i += 256u) {
            tg_buf.bnd.idx[i] = 0x7FFFFFFF;
            tg_buf.bnd.ord[i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint half_p = P >> 1u;
        for (uint k_sz = 2u; k_sz <= P; k_sz <<= 1u) {
            for (uint j_sz = k_sz >> 1u; j_sz > 0u; j_sz >>= 1u) {
                const uint block_mask = j_sz - 1u;
                for (uint pair_id = tid; pair_id < half_p; pair_id += 256u) {
                    uint idx0 = ((pair_id & ~block_mask) << 1u) | (pair_id & block_mask);
                    uint idx1 = idx0 | j_sz;
                    uint o0 = tg_buf.bnd.ord[idx0];
                    uint o1 = tg_buf.bnd.ord[idx1];
                    int i0 = tg_buf.bnd.idx[idx0];
                    int i1 = tg_buf.bnd.idx[idx1];
                    bool desc = ((idx0 & k_sz) == 0u);
                    bool gt = (o0 > o1) || (o0 == o1 && (stable_ties ? i0 > i1 : i0 < i1));
                    if (desc ? (!gt) : gt) {
                        tg_buf.bnd.ord[idx0] = o1;
                        tg_buf.bnd.ord[idx1] = o0;
                        tg_buf.bnd.idx[idx0] = i1;
                        tg_buf.bnd.idx[idx1] = i0;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < need_bnd; i += 256u) {
            out_row[n_strict + i] = tg_buf.bnd.idx[i];
        }
        return;
    }

    // Constant-score overflow fast path: every item in b_thresh has identical FP32 bits.
    if (!stable_ties && atomic_load_explicit(&tg_bnd_min_o, memory_order_relaxed)
        == atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed)) return;

    // Exact MSB radix fallback over boundary bin [min_o, max_o] with vectorized float4 loads,
    // tight live ranges (<= 39 GPRs on Apple10), skipping invariant high bit groups & Pass 6.
    uint prefix_val = 0u;
    uint need_rem = need_bnd;
    uint pass_start = 0u;
    {
        uint mn = atomic_load_explicit(&tg_bnd_min_o, memory_order_relaxed);
        uint mx_o = atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed);
        uint df = mn ^ mx_o;
        if (df == 0u) {
            pass_start = 3u;
            prefix_val = mn;
        } else if ((df >> 10u) == 0u) {
            pass_start = 2u;
            prefix_val = mn & 0xFFFFFC00u;
        } else if ((df >> 21u) == 0u) {
            pass_start = 1u;
            prefix_val = mn & 0xFFE00000u;
        }
    }

    #pragma clang loop unroll(disable)
    for (uint pass = pass_start; pass < 3u; ++pass) {
        const uint nb = (pass == 2u) ? 1024u : 2048u;
        for (uint i = tid; i < nb; i += 256u) {
            atomic_store_explicit(&tg_buf.hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint sh = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
            const uint msk = (pass == 2u) ? 0x3FFu : 0x7FFu;
            const uint pm = (pass == 0u) ? 0u : ((pass == 1u) ? 0xFFE00000u : 0xFFFFFC00u);
            const uint mn = atomic_load_explicit(&tg_bnd_min_o, memory_order_relaxed);
            const uint mx_o = atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed);
            for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
                float4 v4 = _load_f4(row_sc + base);
                #pragma clang loop unroll(disable)
                for (uint j = 0u; j < 4u; ++j) {
                    uint o = float_to_ord32(v4[j]);
                    if (o >= mn && o <= mx_o && (o & pm) == prefix_val) {
                        atomic_fetch_add_explicit(&tg_buf.hist[(o >> sh) & msk], 1u, memory_order_relaxed);
                    }
                }
            }
            if (vec_lim + tid < scan_lim) {
                uint o = float_to_ord32(row_sc[vec_lim + tid]);
                if (o >= mn && o <= mx_o && (o & pm) == prefix_val) {
                    atomic_fetch_add_explicit(&tg_buf.hist[(o >> sh) & msk], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint s_loc = 0u;
        #pragma clang loop unroll(disable)
        for (uint j = 0u; j < 8u; ++j) {
            uint idx_desc = tid * 8u + j;
            s_loc += (idx_desc < nb)
                ? atomic_load_explicit(&tg_buf.hist[(nb - 1u) - idx_desc], memory_order_relaxed)
                : 0u;
        }
        uint ex = simd_prefix_exclusive_sum(s_loc);
        uint tot = simd_sum(s_loc);
        if (lane == 0u) sg_sums[sg] = tot;
        if (tid == 0u) {
            sh_bthresh = 0u;
            sh_nstrict = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint off = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) off += sg_sums[s];
        }
        uint r_cur = off + ex;
        #pragma clang loop unroll(disable)
        for (uint j = 0u; j < 8u; ++j) {
            uint idx_desc = tid * 8u + j;
            if (idx_desc < nb) {
                uint v = atomic_load_explicit(&tg_buf.hist[(nb - 1u) - idx_desc], memory_order_relaxed);
                uint nxt = r_cur + v;
                if (r_cur < need_rem && nxt >= need_rem) {
                    sh_bthresh = (nb - 1u) - idx_desc;
                    sh_nstrict = r_cur;
                }
                r_cur = nxt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sh2 = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
        prefix_val |= (sh_bthresh << sh2);
        need_rem -= sh_nstrict;
    }

    if (tid == 0u) {
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
    }
    // Synchronize prior Pass-2 optimistic device writes to `out_row[n_strict..topk-1]`
    // before the overflow radix emit overwrites the boundary slice (MSL §6.10).
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint n_bnd_gt = need_bnd - need_rem;
    const uint mx_o = atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed);
    if (stable_ties) {
        // Oversized boundary. Reserve the tail for the highest indices tied at
        // the exact cutoff. A single SIMD group can stop as soon as it fills
        // those slots, independent of the order in which threads reach them.
        if (sg == 0u) {
            uint written = 0u;
            for (uint end = scan_lim; end > 0u && written < need_rem; end -= min(end, 32u)) {
                uint idx = end - 1u - lane;
                uint hit = lane < end && float_to_ord32(row_sc[idx]) == prefix_val;
                uint pos = written + simd_prefix_exclusive_sum(hit);
                if (hit && pos < need_rem) out_row[topk - need_rem + pos] = int(idx);
                written += simd_sum(hit);
            }
        }
        if (n_bnd_gt == 0u) return;
    }
    for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
        float4 v4 = _load_f4(row_sc + base);
        #pragma clang loop unroll(disable)
        for (uint j = 0u; j < 4u; ++j) {
            uint o = float_to_ord32(v4[j]);
            if (o > prefix_val && o <= mx_o) {
                uint pos = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
                if (pos < n_bnd_gt) out_row[n_strict + pos] = int(base + j);
            } else if (!stable_ties && o == prefix_val) {
                uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                if (pos < need_rem) out_row[n_strict + n_bnd_gt + pos] = int(base + j);
            }
        }
    }
    if (vec_lim + tid < scan_lim) {
        uint idx = vec_lim + tid;
        uint o = float_to_ord32(row_sc[idx]);
        if (o > prefix_val && o <= mx_o) {
            uint pos = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
            if (pos < n_bnd_gt) out_row[n_strict + pos] = int(idx);
        } else if (!stable_ties && o == prefix_val) {
            uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
            if (pos < need_rem) out_row[n_strict + n_bnd_gt + pos] = int(idx);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="fast_shared_hist11_fp16bin_topk_f32_1tg" + ("_stable" if stable_ties else ""),
        input_names=["scores", "complete", "cfg"],
        output_names=["blocks"],
        header=_HIST11_METAL_HEADER,
        source=f"constexpr bool stable_ties = {str(stable_ties).lower()};\n" + source,
    )


def _float32_to_ord32_mlx(scores: mx.array) -> mx.array:
    """Order-preserving float32 -> uint32 bijection matching Metal `float_to_ord32`.

    Valid IEEE-754 floats map strictly into `[0x007FFFFF, 0xFFFFFFFF]` (with `-inf`
    at `0x007FFFFF`, `-0.0` normalized to `+0.0` at `0x80000000`, and `NaN` at
    `0xFFFFFFFF`), leaving `0u` strictly below every valid float including `-inf`.
    """
    fb = mx.contiguous(scores.astype(mx.float32)).view(mx.uint32)  # guard: allow-fp32
    sign_bit = mx.array(0x80000000, dtype=mx.uint32)
    abs_mask = mx.array(0x7FFFFFFF, dtype=mx.uint32)
    inf_bits = mx.array(0x7F800000, dtype=mx.uint32)
    max_u32 = mx.array(0xFFFFFFFF, dtype=mx.uint32)
    zero_u32 = mx.array(0, dtype=mx.uint32)
    is_nan = (fb & abs_mask) > inf_bits
    fb_norm = mx.where(fb == sign_bit, zero_u32, fb)
    is_neg = (fb_norm & sign_bit) != zero_u32
    ord32 = mx.where(is_neg, fb_norm ^ max_u32, fb_norm | sign_bit)
    return mx.where(is_nan, max_u32, ord32)


def _argpartition_topk_fallback(
    scores: mx.array,
    complete: mx.array,
    k: int,
) -> mx.array:
    n = int(scores.shape[-1])
    eff_comp = mx.clip(complete.astype(mx.int32), 0, n)
    steps = mx.arange(n, dtype=mx.int32)
    ord_sc = _float32_to_ord32_mlx(scores)
    # Assign 0u (< -inf == 0x007FFFFF) to masked/padded slots so valid -inf scores
    # strictly outrank masked positions when k < eff_comp < n.
    sc = mx.where(steps < eff_comp[..., None], ord_sc, mx.array(0, dtype=mx.uint32))
    if n < k:
        sc = mx.pad(
            sc,
            [(0, 0)] * (sc.ndim - 1) + [(0, k - n)],
            constant_values=0,
        )
    blocks = mx.argpartition(sc, kth=-k, axis=-1)[..., -k:].astype(mx.int32)
    blocks = mx.where(blocks < eff_comp[..., None], blocks, -1)
    k_steps = mx.arange(k, dtype=mx.int32)
    short_blocks = mx.where(k_steps < eff_comp[..., None], k_steps, -1)
    return mx.where(eff_comp[..., None] <= k, short_blocks, blocks)


def hist11_fp16bin_topk_f32_metal(
    scores: mx.array,
    complete: mx.array | None = None,
    *,
    k: int = 512,
    force_metal: bool = False,
    stable_ties: bool = False,
) -> mx.array:
    """Select exact FP32 top-`k` block indices along the last axis of `scores` (`[..., N]`).

    Valid indices are restricted to `[0, min(N, complete))` per row; positions beyond `complete`
    are filled with `-1`. Falls back seamlessly to `mx.argpartition` on CPU or when `N <= k`.
    On Metal, `stable_ties` selects the highest indices at an equal-score cutoff,
    matching the last k positions of a stable ascending sort. Output order is unspecified.
    """
    if scores.ndim < 1:
        raise ValueError(f"scores must have at least 1 dimension, got shape {scores.shape}")
    kk = int(k)
    if kk < 1:
        raise ValueError(f"k must be positive, got {k!r}")
    orig_shape = tuple(int(d) for d in scores.shape)
    n = orig_shape[-1]
    lead_shape = orig_shape[:-1]
    n_rows = int(math.prod(lead_shape)) if lead_shape else 1

    if complete is None:
        comp_arr = mx.full(lead_shape, n, dtype=mx.int32)
    else:
        comp_arr = complete.astype(mx.int32)
        if tuple(int(d) for d in comp_arr.shape) != lead_shape:
            raise ValueError(
                f"complete shape {comp_arr.shape} must match scores leading shape {lead_shape}"
            )

    if n_rows == 0:
        return mx.zeros((*lead_shape, kk), dtype=mx.int32)

    use_metal = (
        (_is_gpu_metal() and n > kk)
        if force_metal
        else should_use_hist11_topk_metal(n_rows, n, kk)
    )
    if not use_metal:
        return _argpartition_topk_fallback(scores, comp_arr, kk)

    sc_2d = mx.contiguous(scores.reshape(n_rows, n).astype(mx.float32))  # guard: allow-fp32
    comp_1d = mx.contiguous(comp_arr.reshape(n_rows))
    cfg = mx.array([kk], dtype=mx.uint32)
    (blk,) = _build_hist11_fp16bin_topk_f32_kernel(stable_ties=stable_ties)(
        inputs=[sc_2d, comp_1d, cfg],
        output_shapes=[(n_rows, kk)],
        output_dtypes=[mx.int32],
        grid=(256, n_rows, 1),
        threadgroup=(256, 1, 1),
    )
    return blk.reshape(*lead_shape, kk)


__all__ = [
    "BATCHED_DECODE_TOPK_MIN_COLS",
    "BATCHED_DECODE_TOPK_MIN_ROWS",
    "PREFILL_TOPK_MIN_COLS",
    "PREFILL_TOPK_MIN_ROWS",
    "hist11_fp16bin_topk_f32_metal",
    "should_use_hist11_topk_metal",
]
