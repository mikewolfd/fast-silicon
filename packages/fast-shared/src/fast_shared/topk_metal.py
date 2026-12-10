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
     writes exact ties directly in Pass 2 (`O(N)`, zero sorting).
  2. Non-constant boundary overflow (`n_bnd > 1024` and `min_ord32 != max_ord32`, e.g. >1024
     distinct scores clustered inside one FP16 bin or `> 65504`): runs an inline exact 3-pass
     11-bit/11-bit/10-bit MSB radix narrowing over `ord32` right inside threadgroup SRAM.
- 100.00% bit-exact FP32 top-K equivalence with `mx.argpartition` (including `±inf`, `NaN`,
  `-0.0/+0.0`, causal `-1` padding for `complete < k`, and exact tie semantics).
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
def _build_hist11_fp16bin_topk_f32_kernel():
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

    const device float* row_sc = scores + size_t(row) * size_t(N);

    // 8 KiB histogram + 8 KiB boundary buffer = 16 KiB threadgroup SRAM.
    threadgroup atomic_uint tg_hist[2048];
    threadgroup int tg_bnd_idx[MAX_BND];
    threadgroup uint tg_bnd_ord[MAX_BND];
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
        atomic_store_explicit(&tg_hist[i * 256u + tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: coalesced 4-byte-aligned packed_float4 scan -> FP16-resolution 2048-bin histogram in SRAM.
    const uint vec_lim = scan_lim & ~3u;
    for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
        float4 v4 = float4(*(const device packed_float4*)(row_sc + base));
        atomic_fetch_add_explicit(&tg_hist[float_to_bin11_fp16(v4.x)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_hist[float_to_bin11_fp16(v4.y)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_hist[float_to_bin11_fp16(v4.z)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg_hist[float_to_bin11_fp16(v4.w)], 1u, memory_order_relaxed);
    }
    if (vec_lim + tid < scan_lim) {
        atomic_fetch_add_explicit(
            &tg_hist[float_to_bin11_fp16(row_sc[vec_lim + tid])],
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
        uint v = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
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

    // Pass 2: emit strict winners (b > b_thresh) directly to out_row and stage boundary bin.
    for (uint base = tid * 4u; base < vec_lim; base += 1024u) {
        float4 v4 = float4(*(const device packed_float4*)(row_sc + base));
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
                        tg_bnd_idx[pos] = int(base + j);
                        tg_bnd_ord[pos] = o;
                    }
                } else {
                    atomic_fetch_min_explicit(&tg_bnd_min_o, o, memory_order_relaxed);
                    atomic_fetch_max_explicit(&tg_bnd_max_o, o, memory_order_relaxed);
                    uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                    if (pos < need_bnd) {
                        out_row[n_strict + pos] = int(base + j);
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
                    tg_bnd_idx[pos] = int(idx);
                    tg_bnd_ord[pos] = o;
                }
            } else {
                atomic_fetch_min_explicit(&tg_bnd_min_o, o, memory_order_relaxed);
                atomic_fetch_max_explicit(&tg_bnd_max_o, o, memory_order_relaxed);
                uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
                if (pos < need_bnd) {
                    out_row[n_strict + pos] = int(idx);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need_bnd == 0u) return;

    if (fits_sram) {
        const uint n_bnd = min(atomic_load_explicit(&tg_bnd_cnt, memory_order_relaxed), MAX_BND);
        for (uint i = tid; i < n_bnd; i += 256u) {
            uint my_o = tg_bnd_ord[i];
            int my_id = tg_bnd_idx[i];
            uint rank = 0u;
            for (uint j = 0u; j < n_bnd; ++j) {
                uint oj = tg_bnd_ord[j];
                if (oj > my_o || (oj == my_o && tg_bnd_idx[j] < my_id)) {
                    rank += 1u;
                }
            }
            if (rank < need_bnd) {
                out_row[n_strict + rank] = my_id;
            }
        }
        return;
    }

    // Constant-score overflow fast path: every item in b_thresh has identical FP32 bits.
    uint min_o = atomic_load_explicit(&tg_bnd_min_o, memory_order_relaxed);
    uint max_o = atomic_load_explicit(&tg_bnd_max_o, memory_order_relaxed);
    if (min_o == max_o) return;

    // Exact 3-pass 32-bit MSB radix fallback in TG SRAM for non-constant overflow rows.
    uint prefix_val = 0u;
    uint need_rem = topk;
    const uint shifts[3] = {21u, 10u, 0u};
    const uint masks[3]  = {0x7FFu, 0x7FFu, 0x3FFu};
    const uint nbins[3]  = {2048u, 2048u, 1024u};
    const uint pmasks[3] = {0x00000000u, 0xFFE00000u, 0xFFFFFC00u};

    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint sh = shifts[pass];
        const uint msk = masks[pass];
        const uint nb = nbins[pass];
        const uint pm = pmasks[pass];

        for (uint i = tid; i < 2048u; i += 256u) {
            atomic_store_explicit(&tg_hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < scan_lim; i += 256u) {
            uint o = float_to_ord32(row_sc[i]);
            if ((o & pm) == prefix_val) {
                atomic_fetch_add_explicit(&tg_hist[(o >> sh) & msk], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint loc[8];
        uint s_loc = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint idx_desc = tid * 8u + j;
            uint v = (idx_desc < nb) ? atomic_load_explicit(&tg_hist[(nb - 1u) - idx_desc], memory_order_relaxed) : 0u;
            loc[j] = v;
            s_loc += v;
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
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) off += sg_sums[s];
        }
        uint r_cur = off + ex;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint idx_desc = tid * 8u + j;
            if (idx_desc < nb) {
                uint nxt = r_cur + loc[j];
                if (r_cur < need_rem && nxt >= need_rem) {
                    sh_bthresh = (nb - 1u) - idx_desc;
                    sh_nstrict = r_cur;
                }
                r_cur = nxt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val |= (sh_bthresh << sh);
        need_rem -= sh_nstrict;
    }

    const uint o_thresh = prefix_val;
    if (tid == 0u) {
        atomic_store_explicit(&tg_strict_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_bnd_cnt, 0u, memory_order_relaxed);
    }
    // Synchronize prior Pass-2 optimistic device writes to `out_row` across simdgroups
    // before the 3-pass radix fallback overwrites `out_row` (MSL §6.10).
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint my_gt = 0u;
    for (uint i = tid; i < scan_lim; i += 256u) {
        if (float_to_ord32(row_sc[i]) > o_thresh) my_gt += 1u;
    }
    uint sg_gt = simd_sum(my_gt);
    if (lane == 0u) sg_sums[sg] = sg_gt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total_gt = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3]
                  + sg_sums[4] + sg_sums[5] + sg_sums[6] + sg_sums[7];
    uint tie_budget = (topk > total_gt) ? (topk - total_gt) : 0u;

    for (uint i = tid; i < scan_lim; i += 256u) {
        uint o = float_to_ord32(row_sc[i]);
        if (o > o_thresh) {
            uint pos = atomic_fetch_add_explicit(&tg_strict_cnt, 1u, memory_order_relaxed);
            if (pos < total_gt) out_row[pos] = int(i);
        } else if (o == o_thresh) {
            uint pos = atomic_fetch_add_explicit(&tg_bnd_cnt, 1u, memory_order_relaxed);
            if (pos < tie_budget) out_row[total_gt + pos] = int(i);
        }
    }
    """
    return mx.fast.metal_kernel(
        name="fast_shared_hist11_fp16bin_topk_f32_1tg",
        input_names=["scores", "complete", "cfg"],
        output_names=["blocks"],
        header=_HIST11_METAL_HEADER,
        source=source,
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
) -> mx.array:
    """Select exact FP32 top-`k` block indices along the last axis of `scores` (`[..., N]`).

    Valid indices are restricted to `[0, min(N, complete))` per row; positions beyond `complete`
    are filled with `-1`. Falls back seamlessly to `mx.argpartition` on CPU or when `N <= k`.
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
    (blk,) = _build_hist11_fp16bin_topk_f32_kernel()(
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
