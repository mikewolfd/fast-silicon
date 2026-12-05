"""Exact per-row BF16 projections for short speculative verification windows.

Use these helpers at R <= 5, where R is batch size times sequence length and
each row should match a single-token decode. At R >= 8, prefer the native
batched matmul when throughput matters more than matching that rounding order.
The cutoff is dispatch guidance for callers, not a limit on the exact helpers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx


_MULTI_ROW_QMV_KERNELS: dict[tuple[int, int, int, int, int, str], Any] = {}
_MULTI_ROW_GEMV_KERNELS: dict[tuple[int, int, int], Any] = {}


def _get_multi_row_qmv_kernel(
    n_rows: int, in_d: int, out_d: int, group_size: int, bits: int, variant: str
) -> Any:
    key = (n_rows, in_d, out_d, group_size, bits, variant)
    kern = _MULTI_ROW_QMV_KERNELS.get(key)
    if kern is not None:
        return kern

    if variant == "quad":
        src = f"""
    constexpr int R = {n_rows};
    constexpr int IN_D = {in_d};
    constexpr int OUT_D = {out_d};
    constexpr int GS = {group_size};
    constexpr int BITS = {bits};
    constexpr int PF = 32 / BITS;
    constexpr int VPT = IN_D / 4;
    constexpr int PPT = VPT / PF;
    constexpr int STEP = GS / VPT;

    uint tid_y = threadgroup_position_in_grid.y;
    uint q_gid = quadgroup_index_in_threadgroup;
    uint q_lid = thread_index_in_quadgroup;

    int in_w = IN_D / PF;
    int in_g = IN_D / GS;
    int out_row = (int)tid_y * 64 + (int)q_gid;

    const device uint32_t* wp = w + (size_t)out_row * in_w + q_lid * PPT;
    const device bfloat* sp = scales + (size_t)out_row * in_g + q_lid / STEP;
    const device bfloat* bp = biases + (size_t)out_row * in_g + q_lid / STEP;

    float x_th[R][VPT];
    float sum_x[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        const device bfloat* xr = x + (size_t)r * IN_D + q_lid * VPT;
        float s = 0.0f;
        if (BITS == 2) {{
            #pragma unroll
            for (int i = 0; i < VPT; i += 4) {{
                s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
                x_th[r][i] = float(xr[i]);
                x_th[r][i + 1] = float(xr[i + 1]) / 4.0f;
                x_th[r][i + 2] = float(xr[i + 2]) / 16.0f;
                x_th[r][i + 3] = float(xr[i + 3]) / 64.0f;
            }}
        }} else if (BITS == 4) {{
            #pragma unroll
            for (int i = 0; i < VPT; i += 4) {{
                s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
                x_th[r][i] = float(xr[i]);
                x_th[r][i + 1] = float(xr[i + 1]) / 16.0f;
                x_th[r][i + 2] = float(xr[i + 2]) / 256.0f;
                x_th[r][i + 3] = float(xr[i + 3]) / 4096.0f;
            }}
        }} else {{
            #pragma unroll
            for (int i = 0; i < VPT; ++i) {{
                s += float(xr[i]);
                x_th[r][i] = float(xr[i]);
            }}
        }}
        sum_x[r] = s;
    }}

    float res[R][8];
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        #pragma unroll
        for (int row = 0; row < 8; ++row) {{
            res[r][row] = 0.0f;
        }}
    }}

    #pragma unroll
    for (int row = 0; row < 8; ++row) {{
        if (row * 8 + out_row < OUT_D) {{
            const device uint8_t* wl = (const device uint8_t*)(wp + (size_t)row * in_w * 8);
            float sv = float(*(sp + (size_t)row * in_g * 8));
            float bv = float(*(bp + (size_t)row * in_g * 8));
            if (BITS == 2) {{
                uint8_t w_reg[VPT / 4];
                #pragma unroll
                for (int i = 0; i < VPT / 4; ++i) w_reg[i] = wl[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT / 4; ++i) {{
                        uint8_t wb = w_reg[i];
                        acc += (x_th[r][4 * i] * (wb & 0x03) +
                                x_th[r][4 * i + 1] * (wb & 0x0c) +
                                x_th[r][4 * i + 2] * (wb & 0x30) +
                                x_th[r][4 * i + 3] * (wb & 0xc0));
                    }}
                    res[r][row] += sv * acc + sum_x[r] * bv;
                }}
            }} else if (BITS == 4) {{
                const device uint16_t* ws16 = (const device uint16_t*)wl;
                uint16_t w_reg[VPT / 4];
                #pragma unroll
                for (int i = 0; i < VPT / 4; ++i) w_reg[i] = ws16[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT / 4; ++i) {{
                        uint16_t ww = w_reg[i];
                        acc += (x_th[r][4 * i] * (ww & 0x000f) +
                                x_th[r][4 * i + 1] * (ww & 0x00f0) +
                                x_th[r][4 * i + 2] * (ww & 0x0f00) +
                                x_th[r][4 * i + 3] * (ww & 0xf000));
                    }}
                    res[r][row] += sv * acc + sum_x[r] * bv;
                }}
            }} else {{
                uint8_t w_reg[VPT];
                #pragma unroll
                for (int i = 0; i < VPT; ++i) w_reg[i] = wl[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT; ++i) {{
                        acc += x_th[r][i] * w_reg[i];
                    }}
                    res[r][row] += sv * acc + sum_x[r] * bv;
                }}
            }}
        }}
    }}

    #pragma unroll
    for (int row = 0; row < 8; ++row) {{
        int r_idx = row * 8 + out_row;
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            float v = quad_sum(res[r][row]);
            if (q_lid == 0 && r_idx < OUT_D) {{
                out[(size_t)r * OUT_D + r_idx] = bfloat(v);
            }}
        }}
    }}
        """
    elif variant == "fast":
        ppt = 1 if bits <= 2 else 2
        src = f"""
    constexpr int R = {n_rows};
    constexpr int IN_D = {in_d};
    constexpr int OUT_D = {out_d};
    constexpr int GS = {group_size};
    constexpr int BITS = {bits};
    constexpr int PF = 32 / BITS;
    constexpr int PPT = {ppt};
    constexpr int VPT = PF * PPT;
    constexpr int BLK = VPT * 32;
    constexpr int STEP = GS / VPT;

    uint tid_y = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint sl = thread_index_in_simdgroup;

    int in_w = IN_D * 4 / PF;
    int in_g = IN_D / GS;
    int out_row = (int)tid_y * 8 + (int)sg * 4;
    if (out_row >= OUT_D) return;
    int last_row = min(3, OUT_D - 1 - out_row);

    const device uint8_t* ws = (const device uint8_t*)w + (size_t)out_row * in_w + sl * PPT * 4;
    const device bfloat* sp = scales + (size_t)out_row * in_g + sl / STEP;
    const device bfloat* bp = biases + (size_t)out_row * in_g + sl / STEP;

    float res[R][4];
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        #pragma unroll
        for (int row = 0; row < 4; ++row) {{
            res[r][row] = 0.0f;
        }}
    }}

    float x_th[R][VPT];
    float sum_x[R];
    for (int k = 0; k < IN_D; k += BLK) {{
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            const device bfloat* xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            if (BITS == 2) {{
                #pragma unroll
                for (int i = 0; i < VPT; i += 4) {{
                    s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
                    x_th[r][i] = float(xr[i]);
                    x_th[r][i + 1] = float(xr[i + 1]) / 4.0f;
                    x_th[r][i + 2] = float(xr[i + 2]) / 16.0f;
                    x_th[r][i + 3] = float(xr[i + 3]) / 64.0f;
                }}
            }} else if (BITS == 4) {{
                #pragma unroll
                for (int i = 0; i < VPT; i += 4) {{
                    s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
                    x_th[r][i] = float(xr[i]);
                    x_th[r][i + 1] = float(xr[i + 1]) / 16.0f;
                    x_th[r][i + 2] = float(xr[i + 2]) / 256.0f;
                    x_th[r][i + 3] = float(xr[i + 3]) / 4096.0f;
                }}
            }} else {{
                #pragma unroll
                for (int i = 0; i < VPT; ++i) {{
                    s += float(xr[i]);
                    x_th[r][i] = float(xr[i]);
                }}
            }}
            sum_x[r] = s;
        }}

        #pragma unroll
        for (int row = 0; row < 4; ++row) {{
            int src_r = min(row, last_row);
            const device uint8_t* wl = ws + (size_t)src_r * in_w;
            float sv = float(*(sp + (size_t)src_r * in_g));
            float bv = float(*(bp + (size_t)src_r * in_g));
            if (BITS == 2) {{
                uint8_t w_reg[VPT / 4];
                #pragma unroll
                for (int i = 0; i < VPT / 4; ++i) w_reg[i] = wl[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT / 4; ++i) {{
                        uint8_t wb = w_reg[i];
                        acc += (x_th[r][4 * i] * (wb & 0x03) +
                                x_th[r][4 * i + 1] * (wb & 0x0c) +
                                x_th[r][4 * i + 2] * (wb & 0x30) +
                                x_th[r][4 * i + 3] * (wb & 0xc0));
                    }}
                    res[r][row] += sv * acc + sum_x[r] * bv;
                }}
            }} else if (BITS == 4) {{
                const device uint16_t* ws16 = (const device uint16_t*)wl;
                uint16_t w_reg[VPT / 4];
                #pragma unroll
                for (int i = 0; i < VPT / 4; ++i) w_reg[i] = ws16[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT / 4; ++i) {{
                        uint16_t ww = w_reg[i];
                        acc += (x_th[r][4 * i] * (ww & 0x000f) +
                                x_th[r][4 * i + 1] * (ww & 0x00f0) +
                                x_th[r][4 * i + 2] * (ww & 0x0f00) +
                                x_th[r][4 * i + 3] * (ww & 0xf000));
                    }}
                    res[r][row] += sv * acc + sum_x[r] * bv;
                }}
            }} else {{
                uint8_t w_reg[VPT];
                #pragma unroll
                for (int i = 0; i < VPT; ++i) w_reg[i] = wl[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT; ++i) {{
                        acc += x_th[r][i] * w_reg[i];
                    }}
                    res[r][row] += sv * acc + sum_x[r] * bv;
                }}
            }}
        }}
        ws += BLK * 4 / PF;
        sp += BLK / GS;
        bp += BLK / GS;
    }}

    #pragma unroll
    for (int row = 0; row < 4; ++row) {{
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            float v = simd_sum(res[r][row]);
            if (sl == 0 && row <= last_row) {{
                out[(size_t)r * OUT_D + out_row + row] = bfloat(v);
            }}
        }}
    }}
        """
    else:
        src = f"""
    constexpr int R = {n_rows};
    constexpr int IN_D = {in_d};
    constexpr int OUT_D = {out_d};
    constexpr int GS = {group_size};
    constexpr int BITS = {bits};
    constexpr int PF = 32 / BITS;
    constexpr int VPT = PF;
    constexpr int BLK = VPT * 32;
    constexpr int STEP = GS / VPT;

    uint tid_y = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint sl = thread_index_in_simdgroup;

    int in_w = IN_D * 4 / PF;
    int in_g = IN_D / GS;
    int out_row = (int)tid_y * 8 + (int)sg * 4;
    if (out_row >= OUT_D) return;
    int used_out_row = (OUT_D < 8) ? out_row : min(OUT_D - 4, out_row);
    int n_rows_tile = (OUT_D < 8) ? min(4, OUT_D - out_row) : 4;

    const device uint8_t* ws = (const device uint8_t*)w + (size_t)used_out_row * in_w + sl * 4;
    const device bfloat* sp = scales + (size_t)used_out_row * in_g + sl / STEP;
    const device bfloat* bp = biases + (size_t)used_out_row * in_g + sl / STEP;

    float res[R][4];
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        #pragma unroll
        for (int row = 0; row < 4; ++row) {{
            res[r][row] = 0.0f;
        }}
    }}

    float x_th[R][VPT];
    float sum_x[R];
    int k = 0;
    for (; k < IN_D - BLK; k += BLK) {{
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            const device bfloat* xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            if (BITS == 2) {{
                #pragma unroll
                for (int i = 0; i < VPT; i += 4) {{
                    s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
                    x_th[r][i] = float(xr[i]);
                    x_th[r][i + 1] = float(xr[i + 1]) / 4.0f;
                    x_th[r][i + 2] = float(xr[i + 2]) / 16.0f;
                    x_th[r][i + 3] = float(xr[i + 3]) / 64.0f;
                }}
            }} else if (BITS == 4) {{
                #pragma unroll
                for (int i = 0; i < VPT; i += 4) {{
                    s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
                    x_th[r][i] = float(xr[i]);
                    x_th[r][i + 1] = float(xr[i + 1]) / 16.0f;
                    x_th[r][i + 2] = float(xr[i + 2]) / 256.0f;
                    x_th[r][i + 3] = float(xr[i + 3]) / 4096.0f;
                }}
            }} else {{
                #pragma unroll
                for (int i = 0; i < VPT; ++i) {{
                    s += float(xr[i]);
                    x_th[r][i] = float(xr[i]);
                }}
            }}
            sum_x[r] = s;
        }}
        for (int row = 0; row < n_rows_tile; ++row) {{
            const device uint8_t* wl = ws + (size_t)row * in_w;
            float sv = float(*(sp + (size_t)row * in_g));
            float bv = float(*(bp + (size_t)row * in_g));
            if (BITS == 2) {{
                uint8_t w_reg[VPT / 4];
                #pragma unroll
                for (int i = 0; i < VPT / 4; ++i) w_reg[i] = wl[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT / 4; ++i) {{
                        uint8_t wb = w_reg[i];
                        acc += (x_th[r][4 * i] * (wb & 0x03) +
                                x_th[r][4 * i + 1] * (wb & 0x0c) +
                                x_th[r][4 * i + 2] * (wb & 0x30) +
                                x_th[r][4 * i + 3] * (wb & 0xc0));
                    }}
                    res[r][row] += sv * acc + sum_x[r] * bv;
                }}
            }} else if (BITS == 4) {{
                const device uint16_t* ws16 = (const device uint16_t*)wl;
                uint16_t w_reg[VPT / 4];
                #pragma unroll
                for (int i = 0; i < VPT / 4; ++i) w_reg[i] = ws16[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT / 4; ++i) {{
                        uint16_t ww = w_reg[i];
                        acc += (x_th[r][4 * i] * (ww & 0x000f) +
                                x_th[r][4 * i + 1] * (ww & 0x00f0) +
                                x_th[r][4 * i + 2] * (ww & 0x0f00) +
                                x_th[r][4 * i + 3] * (ww & 0xf000));
                    }}
                    res[r][row] += sv * acc + sum_x[r] * bv;
                }}
            }} else {{
                uint8_t w_reg[VPT];
                #pragma unroll
                for (int i = 0; i < VPT; ++i) w_reg[i] = wl[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT; ++i) {{
                        acc += x_th[r][i] * w_reg[i];
                    }}
                    res[r][row] += sv * acc + sum_x[r] * bv;
                }}
            }}
        }}
        ws += BLK * 4 / PF;
        sp += BLK / GS;
        bp += BLK / GS;
    }}

    int remaining = clamp((int)(IN_D - k - (int)sl * VPT), 0, VPT);
    if (remaining > 0) {{
        for (int r = 0; r < R; ++r) {{
            const device bfloat* xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            if (BITS == 2) {{
                for (int i = 0; i < remaining; i += 4) {{
                    s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
                    x_th[r][i] = float(xr[i]);
                    x_th[r][i + 1] = float(xr[i + 1]) / 4.0f;
                    x_th[r][i + 2] = float(xr[i + 2]) / 16.0f;
                    x_th[r][i + 3] = float(xr[i + 3]) / 64.0f;
                }}
            }} else if (BITS == 4) {{
                for (int i = 0; i < remaining; i += 4) {{
                    s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
                    x_th[r][i] = float(xr[i]);
                    x_th[r][i + 1] = float(xr[i + 1]) / 16.0f;
                    x_th[r][i + 2] = float(xr[i + 2]) / 256.0f;
                    x_th[r][i + 3] = float(xr[i + 3]) / 4096.0f;
                }}
            }} else {{
                for (int i = 0; i < remaining; ++i) {{
                    s += float(xr[i]);
                    x_th[r][i] = float(xr[i]);
                }}
            }}
            for (int i = remaining; i < VPT; ++i) x_th[r][i] = 0.0f;
            sum_x[r] = s;
        }}
        for (int row = 0; row < n_rows_tile; ++row) {{
            const device uint8_t* wl = ws + (size_t)row * in_w;
            float sv = float(*(sp + (size_t)row * in_g));
            float bv = float(*(bp + (size_t)row * in_g));
            for (int r = 0; r < R; ++r) {{
                float acc = 0.0f;
                if (BITS == 2) {{
                    for (int i = 0; i < remaining / 4; ++i) {{
                        uint8_t wb = wl[i];
                        acc += (x_th[r][4 * i] * (wb & 0x03) +
                                x_th[r][4 * i + 1] * (wb & 0x0c) +
                                x_th[r][4 * i + 2] * (wb & 0x30) +
                                x_th[r][4 * i + 3] * (wb & 0xc0));
                    }}
                }} else if (BITS == 4) {{
                    const device uint16_t* ws16 = (const device uint16_t*)wl;
                    for (int i = 0; i < remaining / 4; ++i) {{
                        uint16_t ww = ws16[i];
                        acc += (x_th[r][4 * i] * (ww & 0x000f) +
                                x_th[r][4 * i + 1] * (ww & 0x00f0) +
                                x_th[r][4 * i + 2] * (ww & 0x0f00) +
                                x_th[r][4 * i + 3] * (ww & 0xf000));
                    }}
                }} else {{
                    for (int i = 0; i < remaining; ++i) acc += x_th[r][i] * wl[i];
                }}
                res[r][row] += sv * acc + sum_x[r] * bv;
            }}
        }}
    }}

    for (int row = 0; row < n_rows_tile; ++row) {{
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            float v = simd_sum(res[r][row]);
            if (sl == 0) {{
                out[(size_t)r * OUT_D + used_out_row + row] = bfloat(v);
            }}
        }}
    }}
        """

    kern = mx.fast.metal_kernel(
        name=f"g4_multi_qmv_{variant}_r{n_rows}_i{in_d}_o{out_d}_g{group_size}_b{bits}",
        input_names=["w", "scales", "biases", "x"],
        output_names=["out"],
        source=src,
    )
    _MULTI_ROW_QMV_KERNELS[key] = kern
    return kern


def try_multi_row_qmv_exact_bf16(
    x_3d: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    bits: int,
) -> mx.array | None:
    """Try the Metal-only affine kernel for 2 to 16 rows, or return None."""
    if x_3d.ndim != 3 or x_3d.dtype != mx.bfloat16 or scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16:
        return None
    if bits not in (2, 4, 8) or group_size not in (32, 64, 128):
        return None
    bsz, seq_len, in_d = (int(d) for d in x_3d.shape)
    n_rows = bsz * seq_len
    if not (2 <= n_rows <= 16):
        return None
    out_d = int(weight.shape[0])
    pf = 32 // bits
    if in_d < group_size or in_d % group_size != 0 or int(weight.shape[1]) * pf != in_d:
        return None

    ppt_fast = 1 if bits <= 2 else 2
    blk_fast = pf * ppt_fast * 32
    if in_d in (64, 128) and out_d % 8 == 0 and (in_d // 4) <= group_size and group_size % (in_d // 4) == 0 and (in_d // 4) >= pf:
        variant = "quad"
    elif in_d % blk_fast == 0 and out_d >= 8 and group_size % (pf * ppt_fast) == 0:
        variant = "fast"
    elif group_size % pf == 0:
        variant = "plain"
    else:
        return None

    kern = _get_multi_row_qmv_kernel(n_rows, in_d, out_d, group_size, bits, variant)
    x_contig = mx.contiguous(x_3d).reshape(n_rows, in_d)
    if variant == "quad":
        ny = (out_d + 63) // 64
        grid = (32, ny, 1)
        tg = (32, 1, 1)
    else:
        ny = (out_d + 7) // 8
        grid = (32, ny * 2, 1)
        tg = (32, 2, 1)
    return kern(
        inputs=[weight, scales, biases, x_contig],
        output_shapes=[(bsz, seq_len, out_d)],
        output_dtypes=[mx.bfloat16],
        grid=grid,
        threadgroup=tg,
    )[0]


def try_multi_row_gemv_exact_bf16(x_3d: mx.array, weight: mx.array) -> mx.array | None:
    """Try the Metal-only dense kernel for 2 to 16 rows, or return None."""
    if x_3d.ndim != 3 or x_3d.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16:
        return None
    bsz, seq_len, in_d = (int(d) for d in x_3d.shape)
    n_rows = bsz * seq_len
    out_d = int(weight.shape[0])
    if not (2 <= n_rows <= 16) or in_d < 128 or in_d % 128 != 0 or out_d < 16 or int(weight.shape[1]) != in_d:
        return None

    key = (n_rows, in_d, out_d)
    kern = _MULTI_ROW_GEMV_KERNELS.get(key)
    if kern is None:
        src = f"""
    constexpr int R = {n_rows};
    constexpr int IN_D = {in_d};
    constexpr int OUT_D = {out_d};
    constexpr int BM = 4, TM = 4, TN = 4;
    constexpr int blockM = BM * TM;
    constexpr int blockN = 32 * TN;

    uint tid_x = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint sl = thread_index_in_simdgroup;

    int bm = (int)sg * TM;
    int bn = (int)sl * TN;
    int out_row = (int)tid_x * blockM + bm;
    if (out_row >= OUT_D) return;
    out_row = (out_row + TM <= OUT_D) ? out_row : (OUT_D - TM);

    const device bfloat* mat = w + (size_t)out_row * IN_D;
    float res[R][TM];
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {{
            res[r][tm] = 0.0f;
        }}
    }}

    constexpr int n_iter = IN_D / blockN;
    for (int it = 0; it < n_iter; ++it) {{
        float vc[R][TN];
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            const device bfloat* xv = x + (size_t)r * IN_D + bn;
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) vc[r][tn] = float(xv[tn]);
        }}
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {{
            bfloat inter[TN];
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = mat[(size_t)tm * IN_D + bn + tn];
            #pragma unroll
            for (int r = 0; r < R; ++r) {{
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) {{
                    res[r][tm] += float(inter[tn]) * vc[r][tn];
                }}
            }}
        }}
        bn += blockN;
    }}

    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {{
            #pragma unroll
            for (ushort sn = 16; sn >= 1; sn >>= 1) {{
                res[r][tm] += simd_shuffle_down(res[r][tm], sn);
            }}
            if (sl == 0) {{
                out[(size_t)r * OUT_D + out_row + tm] = bfloat(res[r][tm]);
            }}
        }}
    }}
        """
        kern = mx.fast.metal_kernel(
            name=f"g4_multi_gemv_r{n_rows}_i{in_d}_o{out_d}",
            input_names=["w", "x"],
            output_names=["out"],
            source=src,
        )
        _MULTI_ROW_GEMV_KERNELS[key] = kern

    n_tgs = (out_d + 15) // 16
    x_contig = mx.contiguous(x_3d).reshape(n_rows, in_d)
    return kern(
        inputs=[weight, x_contig],
        output_shapes=[(bsz, seq_len, out_d)],
        output_dtypes=[mx.bfloat16],
        grid=(n_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
    )[0]


def _project_one_row_at_a_time(
    x_3d: mx.array, project: Callable[[mx.array], mx.array]
) -> mx.array:
    bsz, seq_len, in_d = x_3d.shape
    if bsz * seq_len <= 1:
        return project(x_3d)
    rows = x_3d.reshape(bsz * seq_len, 1, in_d)
    out = mx.concatenate([project(rows[i : i + 1]) for i in range(bsz * seq_len)], axis=0)
    return out.reshape(bsz, seq_len, out.shape[-1])


def multi_row_qmv_exact_bf16(
    x_3d: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    group_size: int,
    bits: int,
) -> mx.array | None:
    """Project BF16 rows with affine weights, keeping single-row MLX rounding.

    Reuse weights across rows on Metal for supported 2-, 4-, and 8-bit shapes.
    On CPU or for other MLX-supported configurations (including 6-bit), run
    one native quantized matmul per row.
    """
    if x_3d.ndim != 3 or x_3d.dtype != mx.bfloat16 or scales.dtype != mx.bfloat16 or biases.dtype != mx.bfloat16:
        return None
    if mx.default_device().type == mx.DeviceType.gpu:
        out = try_multi_row_qmv_exact_bf16(
            x_3d, weight, scales, biases, group_size=group_size, bits=bits
        )
        if out is not None:
            return out

    def project(row: mx.array) -> mx.array:
        return mx.quantized_matmul(
            row, weight, scales, biases, transpose=True, group_size=group_size, bits=bits
        )

    return _project_one_row_at_a_time(x_3d, project)


def multi_row_gemv_exact_bf16(x_3d: mx.array, weight: mx.array) -> mx.array | None:
    """Project BF16 rows with dense weights, falling back to one matmul per row."""
    if x_3d.ndim != 3 or x_3d.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16:
        return None
    if mx.default_device().type == mx.DeviceType.gpu:
        out = try_multi_row_gemv_exact_bf16(x_3d, weight)
        if out is not None:
            return out
    transposed = weight.T
    return _project_one_row_at_a_time(x_3d, lambda row: row @ transposed)


__all__ = ["multi_row_gemv_exact_bf16", "multi_row_qmv_exact_bf16"]
