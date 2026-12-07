#!/usr/bin/env python3
"""Track A3 (fs-yuek): Zero-Copy 4D QSA Sparse-Gather BF16 FlashDecoding Metal Kernels.

Eliminates the 41.9 MB/token (`bank[rows[:, None, None], idx]`, `qsa.py:941`) temporary K+V
gather copies in stock `Qwen4SparseAttention._sparse` at `L > 8192` (`k = 2048` = 512 blocks
+ 0..3 causal tail tokens).

Provides two parity-verified 4D zero-copy Metal FlashDecoding paths (taking native 4D
`cache.k_buf` / `cache.v_buf` `[1, Cap, H_kv, 256]` directly — NEVER slicing to 3D!):
  1. `sparse_gather_sdpa_4d_th_qsa_indices_metal`:
     Drop-in upgrade of `sparse_gather_sdpa_4d_th_metal` supporting `survivors_shape[0] == 1`
     (shared across all heads) AND negative sentinel masking (`tok < 0` skipped, matching
     `QSASelection.indices()` `valid` mask bit-accurately!).
  2. `sparse_gather_sdpa_4d_th_qsa_blocks_metal`:
     Direct block-native 4D zero-copy FlashDecoding taking `selection.blocks` `[512]` +
     `[tail_start, key_len]` directly — eliminates ALL 7 `selection.indices()` launches
     (`mx.sort`, `concat`, `where`) AND improves L1 locality via contiguous 4-token block loops!
  3. Both share `splitk_reduce_d256_metal`: a single 16-SIMDgroup Metal reduction replacing
     8 separate MLX ops per layer (80 fewer kernel launches per decode token across 10 layers!).
"""

from __future__ import annotations

from functools import lru_cache
import math

import mlx.core as mx
import numpy as np

HEAD_DIM = 256


@lru_cache(maxsize=4)
def _build_splitk_reduce_d256_kernel(num_splits: int = 8):
    """Single-launch 16-SIMDgroup reduction for Split-K FlashDecoding -> [H_q, 256] bfloat16."""
    source = f"""
    constexpr uint NUM_SPLITS = {num_splits}u;
    const uint lane = thread_index_in_simdgroup; // 0..31
    const uint q_h = threadgroup_position_in_grid.y;
    const uint d0 = lane * 8u;

    const uint base_ml = q_h * NUM_SPLITS;
    float m_all = -1e30f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SPLITS; ++s) {{
        m_all = metal::max(m_all, m_part[base_ml + s]);
    }}

    float w_s[NUM_SPLITS];
    float l_tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < NUM_SPLITS; ++s) {{
        float ls = l_part[base_ml + s];
        float ws = (ls > 0.0f) ? metal::exp(m_part[base_ml + s] - m_all) : 0.0f;
        w_s[s] = ws;
        l_tot += ls * ws;
    }}
    float inv_l = (l_tot > 1e-12f) ? (1.0f / l_tot) : 0.0f;

    float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    #pragma unroll
    for (uint s = 0u; s < NUM_SPLITS; ++s) {{
        float ws = w_s[s];
        if (ws == 0.0f) continue;
        const size_t ob = size_t(base_ml + s) * 256u + d0;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            acc[i] = metal::fma(o_part[ob + i], ws, acc[i]);
        }}
    }}

    const uint out_b = q_h * 256u + d0;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        out[out_b + i] = bfloat(acc[i] * inv_l);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"splitk_reduce_d256_sp{num_splits}",
        input_names=["o_part", "m_part", "l_part"],
        output_names=["out"],
        source=source,
    )


def splitk_reduce_d256_metal(o_part: mx.array, m_part: mx.array, l_part: mx.array, num_splits: int) -> mx.array:
    h_q = int(o_part.shape[0])
    kern = _build_splitk_reduce_d256_kernel(num_splits)
    (out,) = kern(
        inputs=[o_part, m_part, l_part],
        output_shapes=[(h_q, HEAD_DIM)],
        output_dtypes=[mx.bfloat16],
        grid=(32, h_q, 1),
        threadgroup=(32, 1, 1),
    )
    return out


@lru_cache(maxsize=8)
def _build_sparse_gather_sdpa_4d_th_qsa_indices_kernel(gqa_ratio: int, num_splits: int = 8):
    """Zero-copy 4D Split-K BF16 FlashDecoding for [1, cap, H_kv, 256] supporting shared [1,K] & tok<0 mask."""
    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;
    const uint s_rows = survivors_shape[0];
    const uint surv_h = (s_rows == 1u) ? 0u : ((s_rows == Q_shape[0]) ? q_h : kv_h);

    const uint H_KV = K_shape[2];
    const uint top_k = survivors_shape[1];
    const uint d0 = lane * 8u;

    float q_reg[8];
    const uint q_base = q_h * 256u + d0;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (top_k + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint j_start = split_id * chunk;
    const uint j_end = min(j_start + chunk, top_k);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    const uint surv_base = surv_h * top_k;

    for (uint j = j_start + sg; j < j_end; j += 8u) {{
        const int tok_i = survivors[surv_base + j];
        if (tok_i < 0) continue;
        const size_t tok_base = (size_t(uint(tok_i)) * H_KV + kv_h) * 256u + d0;

        float psum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
        }}
        float score = simd_sum(psum) * SCALE;

        float m_new = metal::max(m_val, score);
        float alpha = metal::exp(m_val - m_new);
        float p = metal::exp(score - m_new);
        l_val = metal::fma(l_val, alpha, p);
        m_val = m_new;

        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];

    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = sh_m[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) m_all = metal::max(m_all, sh_m[s]);

        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}

        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const uint o_base = out_slot * 256u + d0;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"sparse_gather_4d_th_qsa_idx_gqa{gqa_ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "survivors"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


def sparse_gather_sdpa_4d_th_qsa_indices_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    survivors_i32: mx.array,
    num_splits: int = 8,
) -> mx.array:
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[2])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_th_qsa_indices_kernel(gqa, num_splits)
    o_part, m_part, l_part = kern(
        inputs=[q_bf16, k_4d_bf16, v_4d_bf16, survivors_i32],
        output_shapes=[(h_q, num_splits, HEAD_DIM), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    return splitk_reduce_d256_metal(o_part, m_part, l_part, num_splits)


@lru_cache(maxsize=8)
def _build_sparse_gather_sdpa_4d_th_qsa_blocks_kernel(gqa_ratio: int, ratio: int = 4, num_splits: int = 8):
    """Direct block-native 4D zero-copy FlashDecoding taking selection.blocks [N_b] + tail_cfg [tail_start, key_len]!"""
    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    source = f"""
    constexpr uint GQA = {gqa_ratio}u;
    constexpr uint RATIO = {ratio}u;
    constexpr uint NUM_SPLITS = {num_splits}u;
    constexpr float SCALE = {scale:.10f}f;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint split_id = threadgroup_position_in_grid.y;
    const uint q_h = threadgroup_position_in_grid.z;
    const uint kv_h = q_h / GQA;

    const uint H_KV = K_shape[2];
    const uint n_blocks = blocks_shape[0];
    const uint d0 = lane * 8u;

    float q_reg[8];
    const uint q_base = q_h * 256u + d0;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) q_reg[i] = float(Q[q_base + i]);

    const uint chunk = (n_blocks + NUM_SPLITS - 1u) / NUM_SPLITS;
    const uint b_start = split_id * chunk;
    const uint b_end = min(b_start + chunk, n_blocks);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float o_reg[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint bi = b_start + sg; bi < b_end; bi += 8u) {{
        const int blk_id = blocks[bi];
        if (blk_id < 0) continue;
        const uint tok0 = uint(blk_id) * RATIO;
        #pragma unroll
        for (uint r = 0u; r < RATIO; ++r) {{
            const size_t tok_base = (size_t(tok0 + r) * H_KV + kv_h) * 256u + d0;
            float psum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
            }}
            float score = simd_sum(psum) * SCALE;

            float m_new = metal::max(m_val, score);
            float alpha = metal::exp(m_val - m_new);
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
            }}
        }}
    }}

    // Handle 0..(RATIO-1) causal tail tokens in split 0, simdgroup 0!
    if (split_id == 0u && sg == 0u) {{
        const uint t_start = uint(tail_cfg[0]);
        const uint t_end   = uint(tail_cfg[1]);
        for (uint tok = t_start; tok < t_end; ++tok) {{
            const size_t tok_base = (size_t(tok) * H_KV + kv_h) * 256u + d0;
            float psum = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                psum = metal::fma(q_reg[i], float(K[tok_base + i]), psum);
            }}
            float score = simd_sum(psum) * SCALE;

            float m_new = metal::max(m_val, score);
            float alpha = metal::exp(m_val - m_new);
            float p = metal::exp(score - m_new);
            l_val = metal::fma(l_val, alpha, p);
            m_val = m_new;

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {{
                o_reg[i] = metal::fma(o_reg[i], alpha, p * float(V[tok_base + i]));
            }}
        }}
    }}

    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8 * 256];

    if (lane == 0u) {{
        sh_m[sg] = m_val;
        sh_l[sg] = l_val;
    }}
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {{
        sh_o[sg * 256u + d0 + i] = o_reg[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {{
        float m_all = sh_m[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) m_all = metal::max(m_all, sh_m[s]);

        float l_all = 0.0f;
        float w_sg[8];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {{
            float w = (sh_l[s] > 0.0f) ? metal::exp(sh_m[s] - m_all) : 0.0f;
            w_sg[s] = w;
            l_all += sh_l[s] * w;
        }}

        const uint out_slot = q_h * NUM_SPLITS + split_id;
        if (lane == 0u) {{
            m_out[out_slot] = m_all;
            l_out[out_slot] = l_all;
        }}
        const uint o_base = out_slot * 256u + d0;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {{
            float acc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {{
                acc = metal::fma(sh_o[s * 256u + d0 + i], w_sg[s], acc);
            }}
            o_out[o_base + i] = acc;
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"sparse_gather_4d_th_qsa_blk_gqa{gqa_ratio}_r{ratio}_sp{num_splits}",
        input_names=["Q", "K", "V", "blocks", "tail_cfg"],
        output_names=["o_out", "m_out", "l_out"],
        source=source,
    )


_TAIL_CFG_CACHE: dict[tuple[int, int], mx.array] = {}


def _get_tail_cfg(tail_start: int, key_len: int) -> mx.array:
    k = (int(tail_start), int(key_len))
    arr = _TAIL_CFG_CACHE.get(k)
    if arr is None:
        arr = mx.array([k[0], k[1]], dtype=mx.int32)
        mx.eval(arr)
        _TAIL_CFG_CACHE[k] = arr
    return arr


def sparse_gather_sdpa_4d_th_qsa_blocks_metal(
    q_bf16: mx.array,
    k_4d_bf16: mx.array,
    v_4d_bf16: mx.array,
    blocks_1d_i32: mx.array,
    tail_start: int,
    key_len: int,
    *,
    ratio: int = 4,
    num_splits: int = 8,
) -> mx.array:
    h_q = int(q_bf16.shape[0])
    h_kv = int(k_4d_bf16.shape[2])
    gqa = h_q // h_kv
    kern = _build_sparse_gather_sdpa_4d_th_qsa_blocks_kernel(gqa, ratio, num_splits)
    tcfg = _get_tail_cfg(tail_start, key_len)
    o_part, m_part, l_part = kern(
        inputs=[q_bf16, k_4d_bf16, v_4d_bf16, blocks_1d_i32, tcfg],
        output_shapes=[(h_q, num_splits, HEAD_DIM), (h_q, num_splits), (h_q, num_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * num_splits, h_q),
        threadgroup=(32, 8, 1),
    )
    return splitk_reduce_d256_metal(o_part, m_part, l_part, num_splits)


def verify_qsa_4d_gather_parity_vs_stock_sparse(qsa_attn_module: object | None = None) -> dict[str, Any]:
    """Verify exact numerical parity (<= 1.5e-2) vs stock QSA `_sparse` across key_len % 4 in {0,1,2,3} & odd 16387!"""
    from fast_qwen4.qsa import BatchQSAKVCache, QSASelection, Qwen4SparseAttention

    rng = np.random.default_rng(20261207)
    attn = qsa_attn_module if qsa_attn_module is not None else Qwen4SparseAttention()
    results = {}
    for key_len in (16384, 16385, 16386, 16387):
        cap = key_len + 16
        complete = key_len // 4
        k_buf = mx.array(rng.standard_normal((1, cap, 2, 256)) * 0.5, dtype=mx.bfloat16)
        v_buf = mx.array(rng.standard_normal((1, cap, 2, 256)) * 0.5, dtype=mx.bfloat16)
        q_4d = mx.array(rng.standard_normal((1, 16, 1, 256)) * 0.5, dtype=mx.bfloat16)
        q_2d = q_4d[0, :, 0, :]
        blk_np = rng.choice(complete, size=512, replace=False).astype(np.int32)
        blocks_3d = mx.array(blk_np[None, None, :], dtype=mx.int32)
        sel = QSASelection(
            blocks=blocks_3d,
            complete=mx.array([[complete]], dtype=mx.int32),
            ends=mx.array([[key_len]], dtype=mx.int32),
            padding=mx.array([0], dtype=mx.int32),
            ratio=4,
            key_len=key_len,
        )
        # Stock QSA _sparse (reference!)
        ref_out = attn._sparse(q_4d, k_buf, v_buf, sel, None, None, (0,))  # (1, 1, 4096)

        # Path 1: 4D indices + valid sentinel -1
        indices, valid = sel.indices()
        surv_i32 = mx.where(valid[0], indices[0], -1)  # (1, 2051)
        got_idx_sp4 = sparse_gather_sdpa_4d_th_qsa_indices_metal(q_2d, k_buf, v_buf, surv_i32, num_splits=4).reshape(1, 1, 4096)
        got_idx_sp8 = sparse_gather_sdpa_4d_th_qsa_indices_metal(q_2d, k_buf, v_buf, surv_i32, num_splits=8).reshape(1, 1, 4096)

        # Path 2: 4D direct block-native (zero selection.indices()!)
        got_blk_sp4 = sparse_gather_sdpa_4d_th_qsa_blocks_metal(
            q_2d, k_buf, v_buf, blocks_3d[0, 0], complete * 4, key_len, ratio=4, num_splits=4
        ).reshape(1, 1, 4096)
        got_blk_sp8 = sparse_gather_sdpa_4d_th_qsa_blocks_metal(
            q_2d, k_buf, v_buf, blocks_3d[0, 0], complete * 4, key_len, ratio=4, num_splits=8
        ).reshape(1, 1, 4096)

        mx.eval(ref_out, got_idx_sp4, got_idx_sp8, got_blk_sp4, got_blk_sp8)
        ref_np = np.array(ref_out.astype(mx.float32))
        d_i4 = float(np.max(np.abs(ref_np - np.array(got_idx_sp4.astype(mx.float32)))))
        d_i8 = float(np.max(np.abs(ref_np - np.array(got_idx_sp8.astype(mx.float32)))))
        d_b4 = float(np.max(np.abs(ref_np - np.array(got_blk_sp4.astype(mx.float32)))))
        d_b8 = float(np.max(np.abs(ref_np - np.array(got_blk_sp8.astype(mx.float32)))))
        assert max(d_i4, d_i8, d_b4, d_b8) <= 1.5e-2, f"fs-yuek parity failed at L={key_len}: {d_i4}, {d_i8}, {d_b4}, {d_b8}"
        results[f"L{key_len}_rem{key_len % 4}"] = {
            "indices_sp4_max_abs_diff": d_i4,
            "indices_sp8_max_abs_diff": d_i8,
            "blocks_sp4_max_abs_diff": d_b4,
            "blocks_sp8_max_abs_diff": d_b8,
            "passed_le_1p5e2": True,
        }
        del k_buf, v_buf, q_4d, q_2d, blocks_3d, ref_out, got_idx_sp4, got_idx_sp8, got_blk_sp4, got_blk_sp8
        mx.clear_cache()

    print(f"[Parity fs-yuek 4D Zero-Copy vs Stock QSA _sparse] PASS: {results}", flush=True)
    return results
