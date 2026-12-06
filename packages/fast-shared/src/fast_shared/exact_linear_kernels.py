"""Exact per-row BF16 projections for short speculative verification windows.

Use these helpers at R <= 16 (especially R <= 8 single-pass), where R is batch
size times sequence length and each row must match single-token decode to 0.0 ULP.
For R in 4..8, kernels hold tile weights in registers and stream activations one
row at a time to eliminate Apple GPU thread-local register spills while reading
the weight matrix only once. For R in 9..16, quantized projections split into two
balanced <= 8-row passes and BF16 GEMV streams with TM=1.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx


_MULTI_ROW_QMV_KERNELS: dict[tuple[int, int, int, int, int, str], Any] = {}
_MULTI_ROW_QMV_356_KERNELS: dict[tuple[int, int, int, int], Any] = {}
_MULTI_ROW_GEMV_KERNELS: dict[tuple[int, int, int], Any] = {}
_ADDRSPACE_CAST_HEADER = """
inline const device uint8_t* _as_u8(const device uint32_t* p) { return (const device uint8_t*)p; }
inline const constant uint8_t* _as_u8(const constant uint32_t* p) { return (const constant uint8_t*)p; }
inline const device uint16_t* _as_u16(const device uint8_t* p) { return (const device uint16_t*)p; }
inline const constant uint16_t* _as_u16(const constant uint8_t* p) { return (const constant uint16_t*)p; }
inline const device uchar4* _as_u8x4(const device uint8_t* p) { return (const device uchar4*)p; }
inline const constant uchar4* _as_u8x4(const constant uint8_t* p) { return (const constant uchar4*)p; }
inline const device bfloat4* _as_bf4(const device bfloat* p) { return (const device bfloat4*)p; }
inline const constant bfloat4* _as_bf4(const constant bfloat* p) { return (const constant bfloat4*)p; }
"""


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

    auto wp = w + (size_t)out_row * in_w + q_lid * PPT;
    auto sp = scales + (size_t)out_row * in_g + q_lid / STEP;
    auto bp = biases + (size_t)out_row * in_g + q_lid / STEP;

    float x_th[R][VPT];
    float sum_x[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        auto xr = x + (size_t)r * IN_D + q_lid * VPT;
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
            auto wl = _as_u8(wp + (size_t)row * in_w * 8);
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
                auto ws16 = _as_u16(wl);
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
    elif variant == "quad_stream":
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

    auto wp = w + (size_t)out_row * in_w + q_lid * PPT;
    auto sp = scales + (size_t)out_row * in_g + q_lid / STEP;
    auto bp = biases + (size_t)out_row * in_g + q_lid / STEP;

    #pragma unroll
    for (int row = 0; row < 8; ++row) {{
        int r_idx = row * 8 + out_row;
        if (r_idx < OUT_D) {{
            auto wl = _as_u8(wp + (size_t)row * in_w * 8);
            float sv = float(*(sp + (size_t)row * in_g * 8));
            float bv = float(*(bp + (size_t)row * in_g * 8));
            if (BITS == 2) {{
                uint8_t w_reg[VPT / 4];
                #pragma unroll
                for (int i = 0; i < VPT / 4; ++i) w_reg[i] = wl[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    auto xr = x + (size_t)r * IN_D + q_lid * VPT;
                    float s = 0.0f;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT / 4; ++i) {{
                        float x0 = float(xr[4 * i]);
                        float x1 = float(xr[4 * i + 1]);
                        float x2 = float(xr[4 * i + 2]);
                        float x3 = float(xr[4 * i + 3]);
                        s += x0 + x1 + x2 + x3;
                        uint8_t wb = w_reg[i];
                        acc += (x0 * (wb & 0x03) +
                                (x1 / 4.0f) * (wb & 0x0c) +
                                (x2 / 16.0f) * (wb & 0x30) +
                                (x3 / 64.0f) * (wb & 0xc0));
                    }}
                    float v = quad_sum(sv * acc + s * bv);
                    if (q_lid == 0) out[(size_t)r * OUT_D + r_idx] = bfloat(v);
                }}
            }} else if (BITS == 4) {{
                auto ws16 = _as_u16(wl);
                uint16_t w_reg[VPT / 4];
                #pragma unroll
                for (int i = 0; i < VPT / 4; ++i) w_reg[i] = ws16[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    auto xr = x + (size_t)r * IN_D + q_lid * VPT;
                    float s = 0.0f;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT / 4; ++i) {{
                        float x0 = float(xr[4 * i]);
                        float x1 = float(xr[4 * i + 1]);
                        float x2 = float(xr[4 * i + 2]);
                        float x3 = float(xr[4 * i + 3]);
                        s += x0 + x1 + x2 + x3;
                        uint16_t ww = w_reg[i];
                        acc += (x0 * (ww & 0x000f) +
                                (x1 / 16.0f) * (ww & 0x00f0) +
                                (x2 / 256.0f) * (ww & 0x0f00) +
                                (x3 / 4096.0f) * (ww & 0xf000));
                    }}
                    float v = quad_sum(sv * acc + s * bv);
                    if (q_lid == 0) out[(size_t)r * OUT_D + r_idx] = bfloat(v);
                }}
            }} else {{
                uint8_t w_reg[VPT];
                #pragma unroll
                for (int i = 0; i < VPT; ++i) w_reg[i] = wl[i];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    auto xr = x + (size_t)r * IN_D + q_lid * VPT;
                    float s = 0.0f;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < VPT; ++i) {{
                        float xv = float(xr[i]);
                        s += xv;
                        acc += xv * w_reg[i];
                    }}
                    float v = quad_sum(sv * acc + s * bv);
                    if (q_lid == 0) out[(size_t)r * OUT_D + r_idx] = bfloat(v);
                }}
            }}
        }}
    }}
        """
    elif variant == "fast_stream":
        ppt = 1 if bits <= 2 else 2
        if bits == 2:
            w_decl = "uint8_t w_reg[2][VPT / 4];"
            w_load = """
            auto wl = ws + (size_t)src_r * in_w;
            #pragma unroll
            for (int i = 0; i < VPT / 4; ++i) w_reg[row][i] = wl[i];"""
            r_body = """
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            float acc[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < VPT / 4; ++i) {
                float x0 = float(xr[4 * i]);
                float x1 = float(xr[4 * i + 1]);
                float x2 = float(xr[4 * i + 2]);
                float x3 = float(xr[4 * i + 3]);
                s += x0 + x1 + x2 + x3;
                float s1 = x1 / 4.0f;
                float s2 = x2 / 16.0f;
                float s3 = x3 / 64.0f;
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    uint8_t wb = w_reg[row][i];
                    acc[row] += (x0 * (wb & 0x03) +
                                 s1 * (wb & 0x0c) +
                                 s2 * (wb & 0x30) +
                                 s3 * (wb & 0xc0));
                }
            }
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                res[r][row] += sv[row] * acc[row] + s * bv[row];
            }"""
        elif bits == 4:
            w_decl = "uint16_t w_reg[2][VPT / 4];"
            w_load = """
            auto ws16 = _as_u16(ws + (size_t)src_r * in_w);
            #pragma unroll
            for (int i = 0; i < VPT / 4; ++i) w_reg[row][i] = ws16[i];"""
            r_body = """
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            float acc[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < VPT / 4; ++i) {
                float x0 = float(xr[4 * i]);
                float x1 = float(xr[4 * i + 1]);
                float x2 = float(xr[4 * i + 2]);
                float x3 = float(xr[4 * i + 3]);
                s += x0 + x1 + x2 + x3;
                float s1 = x1 / 16.0f;
                float s2 = x2 / 256.0f;
                float s3 = x3 / 4096.0f;
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    uint16_t ww = w_reg[row][i];
                    acc[row] += (x0 * (ww & 0x000f) +
                                 s1 * (ww & 0x00f0) +
                                 s2 * (ww & 0x0f00) +
                                 s3 * (ww & 0xf000));
                }
            }
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                res[r][row] += sv[row] * acc[row] + s * bv[row];
            }"""
        else:  # bits == 8 (VPT == 8, 16-byte aligned xr4 & 8-byte aligned wp4)
            w_decl = "uchar4 w_reg0[2]; uchar4 w_reg1[2];"
            w_load = """
            auto wp4 = _as_u8x4(ws + (size_t)src_r * in_w);
            w_reg0[row] = wp4[0];
            w_reg1[row] = wp4[1];"""
            r_body = """
            auto xr4 = _as_bf4(x + (size_t)r * IN_D + k + sl * VPT);
            bfloat4 xv0 = xr4[0];
            bfloat4 xv1 = xr4[1];
            float x0 = float(xv0[0]), x1 = float(xv0[1]), x2 = float(xv0[2]), x3 = float(xv0[3]);
            float x4 = float(xv1[0]), x5 = float(xv1[1]), x6 = float(xv1[2]), x7 = float(xv1[3]);
            float s = 0.0f;
            s += x0; s += x1; s += x2; s += x3;
            s += x4; s += x5; s += x6; s += x7;
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                uchar4 w0 = w_reg0[row];
                uchar4 w1 = w_reg1[row];
                float acc = 0.0f;
                acc += x0 * w0[0]; acc += x1 * w0[1]; acc += x2 * w0[2]; acc += x3 * w0[3];
                acc += x4 * w1[0]; acc += x5 * w1[1]; acc += x6 * w1[2]; acc += x7 * w1[3];
                res[r][row] += sv[row] * acc + s * bv[row];
            }"""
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
    int out_row = (int)tid_y * 8 + (int)sg * 2;
    if (out_row >= OUT_D) return;
    int last_row = min(1, OUT_D - 1 - out_row);

    auto ws = _as_u8(w) + (size_t)out_row * in_w + sl * PPT * 4;
    auto sp = scales + (size_t)out_row * in_g + sl / STEP;
    auto bp = biases + (size_t)out_row * in_g + sl / STEP;

    float res[R][2];
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        res[r][0] = 0.0f;
        res[r][1] = 0.0f;
    }}

    for (int k = 0; k < IN_D; k += BLK) {{
        {w_decl}
        float sv[2];
        float bv[2];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {{
            int src_r = min(row, last_row);
            {w_load}
            sv[row] = float(*(sp + (size_t)src_r * in_g));
            bv[row] = float(*(bp + (size_t)src_r * in_g));
        }}
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            {r_body}
        }}
        ws += BLK * 4 / PF;
        sp += BLK / GS;
        bp += BLK / GS;
    }}

    #pragma unroll
    for (int row = 0; row < 2; ++row) {{
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            float v = simd_sum(res[r][row]);
            if (sl == 0 && row <= last_row) {{
                out[(size_t)r * OUT_D + out_row + row] = bfloat(v);
            }}
        }}
    }}
        """
    elif variant == "plain_stream":
        if bits == 2:
            w_decl = "uint8_t w_reg[2][VPT / 4];"
            w_load = """
            auto wl = ws + (size_t)src_r * in_w;
            #pragma unroll
            for (int i = 0; i < VPT / 4; ++i) w_reg[row][i] = wl[i];"""
            r_body = """
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            float acc[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < VPT / 4; ++i) {
                float x0 = float(xr[4 * i]);
                float x1 = float(xr[4 * i + 1]);
                float x2 = float(xr[4 * i + 2]);
                float x3 = float(xr[4 * i + 3]);
                s += x0 + x1 + x2 + x3;
                float s1 = x1 / 4.0f;
                float s2 = x2 / 16.0f;
                float s3 = x3 / 64.0f;
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    uint8_t wb = w_reg[row][i];
                    acc[row] += (x0 * (wb & 0x03) +
                                 s1 * (wb & 0x0c) +
                                 s2 * (wb & 0x30) +
                                 s3 * (wb & 0xc0));
                }
            }
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                res[r][row] += sv[row] * acc[row] + s * bv[row];
            }"""
            tail_w_load = """
            auto wl = ws + (size_t)src_r * in_w;
            for (int i = 0; i < remaining / 4; ++i) w_reg[row][i] = wl[i];"""
            tail_r_body = """
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            float acc[2] = {0.0f, 0.0f};
            for (int i = 0; i < remaining / 4; ++i) {
                float x0 = float(xr[4 * i]);
                float x1 = float(xr[4 * i + 1]);
                float x2 = float(xr[4 * i + 2]);
                float x3 = float(xr[4 * i + 3]);
                s += x0 + x1 + x2 + x3;
                float s1 = x1 / 4.0f;
                float s2 = x2 / 16.0f;
                float s3 = x3 / 64.0f;
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    uint8_t wb = w_reg[row][i];
                    acc[row] += (x0 * (wb & 0x03) +
                                 s1 * (wb & 0x0c) +
                                 s2 * (wb & 0x30) +
                                 s3 * (wb & 0xc0));
                }
            }
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                res[r][row] += sv[row] * acc[row] + s * bv[row];
            }"""
        elif bits == 4:
            w_decl = "uint16_t w_reg[2][VPT / 4];"
            w_load = """
            auto ws16 = _as_u16(ws + (size_t)src_r * in_w);
            #pragma unroll
            for (int i = 0; i < VPT / 4; ++i) w_reg[row][i] = ws16[i];"""
            r_body = """
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            float acc[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < VPT / 4; ++i) {
                float x0 = float(xr[4 * i]);
                float x1 = float(xr[4 * i + 1]);
                float x2 = float(xr[4 * i + 2]);
                float x3 = float(xr[4 * i + 3]);
                s += x0 + x1 + x2 + x3;
                float s1 = x1 / 16.0f;
                float s2 = x2 / 256.0f;
                float s3 = x3 / 4096.0f;
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    uint16_t ww = w_reg[row][i];
                    acc[row] += (x0 * (ww & 0x000f) +
                                 s1 * (ww & 0x00f0) +
                                 s2 * (ww & 0x0f00) +
                                 s3 * (ww & 0xf000));
                }
            }
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                res[r][row] += sv[row] * acc[row] + s * bv[row];
            }"""
            tail_w_load = """
            auto ws16 = _as_u16(ws + (size_t)src_r * in_w);
            for (int i = 0; i < remaining / 4; ++i) w_reg[row][i] = ws16[i];"""
            tail_r_body = """
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            float acc[2] = {0.0f, 0.0f};
            for (int i = 0; i < remaining / 4; ++i) {
                float x0 = float(xr[4 * i]);
                float x1 = float(xr[4 * i + 1]);
                float x2 = float(xr[4 * i + 2]);
                float x3 = float(xr[4 * i + 3]);
                s += x0 + x1 + x2 + x3;
                float s1 = x1 / 16.0f;
                float s2 = x2 / 256.0f;
                float s3 = x3 / 4096.0f;
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    uint16_t ww = w_reg[row][i];
                    acc[row] += (x0 * (ww & 0x000f) +
                                 s1 * (ww & 0x00f0) +
                                 s2 * (ww & 0x0f00) +
                                 s3 * (ww & 0xf000));
                }
            }
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                res[r][row] += sv[row] * acc[row] + s * bv[row];
            }"""
        else:  # bits == 8 (VPT == 4)
            w_decl = "uint8_t w_reg[2][VPT];"
            w_load = """
            auto wl = ws + (size_t)src_r * in_w;
            #pragma unroll
            for (int i = 0; i < VPT; ++i) w_reg[row][i] = wl[i];"""
            r_body = """
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            float acc[2] = {0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < VPT; ++i) {
                float xv = float(xr[i]);
                s += xv;
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    acc[row] += xv * w_reg[row][i];
                }
            }
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                res[r][row] += sv[row] * acc[row] + s * bv[row];
            }"""
            tail_w_load = """
            auto wl = ws + (size_t)src_r * in_w;
            for (int i = 0; i < remaining; ++i) w_reg[row][i] = wl[i];"""
            tail_r_body = """
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
            float s = 0.0f;
            float acc[2] = {0.0f, 0.0f};
            for (int i = 0; i < remaining; ++i) {
                float xv = float(xr[i]);
                s += xv;
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    acc[row] += xv * w_reg[row][i];
                }
            }
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                res[r][row] += sv[row] * acc[row] + s * bv[row];
            }"""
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
    int out_row = (int)tid_y * 8 + (int)sg * 2;
    if (out_row >= OUT_D) return;
    int last_row = min(1, OUT_D - 1 - out_row);

    auto ws = _as_u8(w) + (size_t)out_row * in_w + sl * 4;
    auto sp = scales + (size_t)out_row * in_g + sl / STEP;
    auto bp = biases + (size_t)out_row * in_g + sl / STEP;

    float res[R][2];
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        res[r][0] = 0.0f;
        res[r][1] = 0.0f;
    }}

    int k = 0;
    for (; k < IN_D - BLK; k += BLK) {{
        {w_decl}
        float sv[2];
        float bv[2];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {{
            int src_r = min(row, last_row);
            {w_load}
            sv[row] = float(*(sp + (size_t)src_r * in_g));
            bv[row] = float(*(bp + (size_t)src_r * in_g));
        }}
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            {r_body}
        }}
        ws += BLK * 4 / PF;
        sp += BLK / GS;
        bp += BLK / GS;
    }}

    int remaining = clamp((int)(IN_D - k - (int)sl * VPT), 0, VPT);
    if (remaining > 0) {{
        {w_decl}
        float sv[2];
        float bv[2];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {{
            int src_r = min(row, last_row);
            {tail_w_load}
            sv[row] = float(*(sp + (size_t)src_r * in_g));
            bv[row] = float(*(bp + (size_t)src_r * in_g));
        }}
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            {tail_r_body}
        }}
    }}

    #pragma unroll
    for (int row = 0; row < 2; ++row) {{
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            float v = simd_sum(res[r][row]);
            if (sl == 0 && row <= last_row) {{
                out[(size_t)r * OUT_D + out_row + row] = bfloat(v);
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

    auto ws = _as_u8(w) + (size_t)out_row * in_w + sl * PPT * 4;
    auto sp = scales + (size_t)out_row * in_g + sl / STEP;
    auto bp = biases + (size_t)out_row * in_g + sl / STEP;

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
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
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
            auto wl = ws + (size_t)src_r * in_w;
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
                auto ws16 = _as_u16(wl);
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

    auto ws = _as_u8(w) + (size_t)used_out_row * in_w + sl * 4;
    auto sp = scales + (size_t)used_out_row * in_g + sl / STEP;
    auto bp = biases + (size_t)used_out_row * in_g + sl / STEP;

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
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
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
            auto wl = ws + (size_t)row * in_w;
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
                auto ws16 = _as_u16(wl);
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
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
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
            auto wl = ws + (size_t)row * in_w;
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
                    auto ws16 = _as_u16(wl);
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
        header=_ADDRSPACE_CAST_HEADER,
        source=src,
    )
    _MULTI_ROW_QMV_KERNELS[key] = kern
    return kern


def _qmv_356_tile(n_rows: int, bits: int) -> tuple[int, int]:
    """Return ``(rows_per_sg, sgs_per_tg)`` for the 3/5/6-bit multi-row kernel."""
    if n_rows <= 3:
        return 4, 2
    if bits == 5 and n_rows >= 7:
        return 1, 4
    return 2, 4


def _get_multi_row_qmv_356_kernel(
    n_rows: int, group_size: int, bits: int, vpt: int
) -> Any:
    """Shape-generic 0.0 ULP multi-row affine QMV Metal kernel for 3-, 5-, and 6-bit weights."""
    key = (n_rows, group_size, bits, vpt)
    kern = _MULTI_ROW_QMV_356_KERNELS.get(key)
    if kern is not None:
        return kern

    bpt = (vpt * bits) // 8
    blk = vpt * 32
    step = group_size // vpt
    rps, sgs = _qmv_356_tile(n_rows, bits)
    rows_per_tg = rps * sgs

    # For R in 4..8, hold RPS tile weights in registers and stream packs of x one row at a time
    # via 16-byte aligned bfloat4 loads so live registers stay well below Apple GPU spill limits.
    if n_rows >= 4:
        if bits == 3:
            n_packs = vpt // 8
            pack_parts: list[str] = []
            for p in range(n_packs):
                ob = p * 3
                pack_parts.append(
                    f"""
            {{
                bfloat4 xv0 = xr4[{2 * p}], xv1 = xr4[{2 * p + 1}];
                float x0 = float(xv0[0]), x1 = float(xv0[1]), x2 = float(xv0[2]), x3 = float(xv0[3]);
                float x4 = float(xv1[0]), x5 = float(xv1[1]), x6 = float(xv1[2]), x7 = float(xv1[3]);
                s += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                float s1 = x1 / 8.0f, s2 = x2 / 64.0f, s3 = x3 / 2.0f;
                float s4 = x4 / 16.0f, s5 = x5 / 128.0f, s6 = x6 / 4.0f, s7 = x7 / 32.0f;
                float s2h = s2 * 256.0f, s5h = s5 * 256.0f;
                #pragma unroll
                for (int row = 0; row < RPS; ++row) {{
                    uint8_t w0 = w_reg[row][{ob}], w1 = w_reg[row][{ob + 1}], w2 = w_reg[row][{ob + 2}];
                    acc[row] += (w0 & 0x07u) * x0;
                    acc[row] += (w0 & 0x38u) * s1;
                    acc[row] += (w0 & 0xc0u) * s2;
                    acc[row] += (w1 & 0x01u) * s2h;
                    acc[row] += (w1 & 0x0eu) * s3;
                    acc[row] += (w1 & 0x70u) * s4;
                    acc[row] += (w1 & 0x80u) * s5;
                    acc[row] += (w2 & 0x03u) * s5h;
                    acc[row] += (w2 & 0x1cu) * s6;
                    acc[row] += (w2 & 0xe0u) * s7;
                }}
            }}"""
                )
        elif bits == 5:
            n_packs = vpt // 8
            pack_parts = []
            for p in range(n_packs):
                ob = p * 5
                pack_parts.append(
                    f"""
            {{
                bfloat4 xv0 = xr4[{2 * p}], xv1 = xr4[{2 * p + 1}];
                float x0 = float(xv0[0]), x1 = float(xv0[1]), x2 = float(xv0[2]), x3 = float(xv0[3]);
                float x4 = float(xv1[0]), x5 = float(xv1[1]), x6 = float(xv1[2]), x7 = float(xv1[3]);
                s += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
                float s1 = x1 / 32.0f, s2 = x2 / 4.0f, s3 = x3 / 128.0f;
                float s4 = x4 / 16.0f, s5 = x5 / 2.0f, s6 = x6 / 64.0f, s7 = x7 / 8.0f;
                float s1h = s1 * 256.0f, s3h = s3 * 256.0f, s4h = s4 * 256.0f, s6h = s6 * 256.0f;
                #pragma unroll
                for (int row = 0; row < RPS; ++row) {{
                    uint8_t w0 = w_reg[row][{ob}], w1 = w_reg[row][{ob + 1}], w2 = w_reg[row][{ob + 2}],
                            w3 = w_reg[row][{ob + 3}], w4 = w_reg[row][{ob + 4}];
                    acc[row] += (w0 & 0x1fu) * x0;
                    acc[row] += (w0 & 0xe0u) * s1;
                    acc[row] += (w1 & 0x03u) * s1h;
                    acc[row] += (w1 & 0x7cu) * s2;
                    acc[row] += (w1 & 0x80u) * s3;
                    acc[row] += (w2 & 0x0fu) * s3h;
                    acc[row] += (w2 & 0xf0u) * s4;
                    acc[row] += (w3 & 0x01u) * s4h;
                    acc[row] += (w3 & 0x3eu) * s5;
                    acc[row] += (w3 & 0xc0u) * s6;
                    acc[row] += (w4 & 0x07u) * s6h;
                    acc[row] += (w4 & 0xf8u) * s7;
                }}
            }}"""
                )
        else:  # bits == 6
            n_packs = vpt // 4
            pack_parts = []
            for p in range(n_packs):
                ob = p * 3
                pack_parts.append(
                    f"""
            {{
                bfloat4 xv0 = xr4[{p}];
                float x0 = float(xv0[0]), x1 = float(xv0[1]), x2 = float(xv0[2]), x3 = float(xv0[3]);
                s += x0 + x1 + x2 + x3;
                float s1 = x1 / 64.0f, s2 = x2 / 16.0f, s3 = x3 / 4.0f;
                float s1h = s1 * 256.0f, s2h = s2 * 256.0f;
                #pragma unroll
                for (int row = 0; row < RPS; ++row) {{
                    uint8_t w0 = w_reg[row][{ob}], w1 = w_reg[row][{ob + 1}], w2 = w_reg[row][{ob + 2}];
                    acc[row] += (w0 & 0x3fu) * x0;
                    acc[row] += (w0 & 0xc0u) * s1;
                    acc[row] += (w1 & 0x0fu) * s1h;
                    acc[row] += (w1 & 0xf0u) * s2;
                    acc[row] += (w2 & 0x03u) * s2h;
                    acc[row] += (w2 & 0xfcu) * s3;
                }}
            }}"""
                )
        packs_code = "\n".join(pack_parts)
        src = f"""
    constexpr int R = {n_rows};
    constexpr int GS = {group_size};
    constexpr int BITS = {bits};
    constexpr int VPT = {vpt};
    constexpr int BPT = {bpt};
    constexpr int BLK = {blk};
    constexpr int STEP = {step};
    constexpr int RPS = {rps};

    int IN_D = int(x_shape[1]);
    int OUT_D = int(w_shape[0]);

    uint tid_y = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint sl = thread_index_in_simdgroup;

    size_t in_w = (size_t(IN_D) * BITS) / 8;
    int in_g = IN_D / GS;
    int out_row = (int)tid_y * {rows_per_tg} + (int)sg * RPS;
    if (out_row >= OUT_D) return;
    int last_row = min(RPS - 1, OUT_D - 1 - out_row);

    auto ws = _as_u8(w) + (size_t)out_row * in_w + sl * BPT;
    auto sp = scales + (size_t)out_row * in_g + sl / STEP;
    auto bp = biases + (size_t)out_row * in_g + sl / STEP;

    float res[R][RPS];
    #pragma unroll
    for (int r = 0; r < R; ++r) {{
        #pragma unroll
        for (int row = 0; row < RPS; ++row) {{
            res[r][row] = 0.0f;
        }}
    }}

    for (int k = 0; k < IN_D; k += BLK) {{
        uint8_t w_reg[RPS][BPT];
        float sv[RPS];
        float bv[RPS];
        #pragma unroll
        for (int row = 0; row < RPS; ++row) {{
            int src_r = min(row, last_row);
            auto wl = ws + (size_t)src_r * in_w;
            #pragma unroll
            for (int b = 0; b < BPT; ++b) w_reg[row][b] = wl[b];
            sv[row] = float(*(sp + (size_t)src_r * in_g));
            bv[row] = float(*(bp + (size_t)src_r * in_g));
        }}
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            auto xr4 = _as_bf4(x + (size_t)r * IN_D + k + sl * VPT);
            float s = 0.0f;
            float acc[RPS];
            #pragma unroll
            for (int row = 0; row < RPS; ++row) acc[row] = 0.0f;
            {packs_code}
            #pragma unroll
            for (int row = 0; row < RPS; ++row) {{
                res[r][row] += sv[row] * acc[row] + s * bv[row];
            }}
        }}
        ws += (size_t(BLK) * BITS) / 8;
        sp += BLK / GS;
        bp += BLK / GS;
    }}

    #pragma unroll
    for (int row = 0; row < RPS; ++row) {{
        #pragma unroll
        for (int r = 0; r < R; ++r) {{
            float v = simd_sum(res[r][row]);
            if (sl == 0 && row <= last_row) {{
                out[(size_t)r * OUT_D + out_row + row] = bfloat(v);
            }}
        }}
    }}
    """
        kern = mx.fast.metal_kernel(
            name=f"g4_multi_qmv356_st_r{n_rows}_rps{rps}_g{group_size}_b{bits}_v{vpt}",
            input_names=["w", "scales", "biases", "x"],
            output_names=["out"],
            header=_ADDRSPACE_CAST_HEADER,
            source=src,
        )
        _MULTI_ROW_QMV_356_KERNELS[key] = kern
        return kern

    # Match MLX quantized.h load_vector + qdot bit-for-bit (0.0 ULP exact on Apple9 & Apple10).
    if bits == 3:
        load_code = """
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < VPT; i += 8) {
                s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3])
                   + float(xr[i + 4]) + float(xr[i + 5]) + float(xr[i + 6]) + float(xr[i + 7]);
                x_th[r][i]     = float(xr[i]);
                x_th[r][i + 1] = float(xr[i + 1]) / 8.0f;
                x_th[r][i + 2] = float(xr[i + 2]) / 64.0f;
                x_th[r][i + 3] = float(xr[i + 3]) / 2.0f;
                x_th[r][i + 4] = float(xr[i + 4]) / 16.0f;
                x_th[r][i + 5] = float(xr[i + 5]) / 128.0f;
                x_th[r][i + 6] = float(xr[i + 6]) / 4.0f;
                x_th[r][i + 7] = float(xr[i + 7]) / 32.0f;
            }
            sum_x[r] = s;"""
        n_packs = vpt // 8
        unpack_parts: list[str] = []
        for p in range(n_packs):
            off_b = p * 3
            off_x = p * 8
            unpack_parts.append(
                f"""
            {{
                auto wp = wl + {off_b};
                uint8_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    acc[r] += (w0 & 0x07u) * x_th[r][{off_x} + 0];
                    acc[r] += (w0 & 0x38u) * x_th[r][{off_x} + 1];
                    acc[r] += (w0 & 0xc0u) * x_th[r][{off_x} + 2];
                    acc[r] += (w1 & 0x01u) * (x_th[r][{off_x} + 2] * 256.0f);
                    acc[r] += (w1 & 0x0eu) * x_th[r][{off_x} + 3];
                    acc[r] += (w1 & 0x70u) * x_th[r][{off_x} + 4];
                    acc[r] += (w1 & 0x80u) * x_th[r][{off_x} + 5];
                    acc[r] += (w2 & 0x03u) * (x_th[r][{off_x} + 5] * 256.0f);
                    acc[r] += (w2 & 0x1cu) * x_th[r][{off_x} + 6];
                    acc[r] += (w2 & 0xe0u) * x_th[r][{off_x} + 7];
                }}
            }}"""
            )
    elif bits == 5:
        load_code = """
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < VPT; i += 8) {
                s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3])
                   + float(xr[i + 4]) + float(xr[i + 5]) + float(xr[i + 6]) + float(xr[i + 7]);
                x_th[r][i]     = float(xr[i]);
                x_th[r][i + 1] = float(xr[i + 1]) / 32.0f;
                x_th[r][i + 2] = float(xr[i + 2]) / 4.0f;
                x_th[r][i + 3] = float(xr[i + 3]) / 128.0f;
                x_th[r][i + 4] = float(xr[i + 4]) / 16.0f;
                x_th[r][i + 5] = float(xr[i + 5]) / 2.0f;
                x_th[r][i + 6] = float(xr[i + 6]) / 64.0f;
                x_th[r][i + 7] = float(xr[i + 7]) / 8.0f;
            }
            sum_x[r] = s;"""
        n_packs = vpt // 8
        unpack_parts = []
        for p in range(n_packs):
            off_b = p * 5
            off_x = p * 8
            unpack_parts.append(
                f"""
            {{
                auto wp = wl + {off_b};
                uint8_t w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3], w4 = wp[4];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    acc[r] += (w0 & 0x1fu) * x_th[r][{off_x} + 0];
                    acc[r] += (w0 & 0xe0u) * x_th[r][{off_x} + 1];
                    acc[r] += (w1 & 0x03u) * (x_th[r][{off_x} + 1] * 256.0f);
                    acc[r] += (w1 & 0x7cu) * x_th[r][{off_x} + 2];
                    acc[r] += (w1 & 0x80u) * x_th[r][{off_x} + 3];
                    acc[r] += (w2 & 0x0fu) * (x_th[r][{off_x} + 3] * 256.0f);
                    acc[r] += (w2 & 0xf0u) * x_th[r][{off_x} + 4];
                    acc[r] += (w3 & 0x01u) * (x_th[r][{off_x} + 4] * 256.0f);
                    acc[r] += (w3 & 0x3eu) * x_th[r][{off_x} + 5];
                    acc[r] += (w3 & 0xc0u) * x_th[r][{off_x} + 6];
                    acc[r] += (w4 & 0x07u) * (x_th[r][{off_x} + 6] * 256.0f);
                    acc[r] += (w4 & 0xf8u) * x_th[r][{off_x} + 7];
                }}
            }}"""
            )
    else:  # bits == 6
        load_code = """
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < VPT; i += 4) {
                s += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
                x_th[r][i]     = float(xr[i]);
                x_th[r][i + 1] = float(xr[i + 1]) / 64.0f;
                x_th[r][i + 2] = float(xr[i + 2]) / 16.0f;
                x_th[r][i + 3] = float(xr[i + 3]) / 4.0f;
            }
            sum_x[r] = s;"""
        n_packs = vpt // 4
        unpack_parts = []
        for p in range(n_packs):
            off_b = p * 3
            off_x = p * 4
            unpack_parts.append(
                f"""
            {{
                auto wp = wl + {off_b};
                uint8_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                #pragma unroll
                for (int r = 0; r < R; ++r) {{
                    acc[r] += (w0 & 0x3fu) * x_th[r][{off_x} + 0];
                    acc[r] += (w0 & 0xc0u) * x_th[r][{off_x} + 1];
                    acc[r] += (w1 & 0x0fu) * (x_th[r][{off_x} + 1] * 256.0f);
                    acc[r] += (w1 & 0xf0u) * x_th[r][{off_x} + 2];
                    acc[r] += (w2 & 0x03u) * (x_th[r][{off_x} + 2] * 256.0f);
                    acc[r] += (w2 & 0xfcu) * x_th[r][{off_x} + 3];
                }}
            }}"""
            )
    unpack_code = "\n".join(unpack_parts)
    src = f"""
    constexpr int R = {n_rows};
    constexpr int GS = {group_size};
    constexpr int BITS = {bits};
    constexpr int VPT = {vpt};
    constexpr int BPT = {bpt};
    constexpr int BLK = {blk};
    constexpr int STEP = {step};

    int IN_D = int(x_shape[1]);
    int OUT_D = int(w_shape[0]);

    uint tid_y = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint sl = thread_index_in_simdgroup;

    size_t in_w = (size_t(IN_D) * BITS) / 8;
    int in_g = IN_D / GS;
    int out_row = (int)tid_y * 8 + (int)sg * 4;
    if (out_row >= OUT_D) return;
    int last_row = min(3, OUT_D - 1 - out_row);

    auto ws = _as_u8(w) + (size_t)out_row * in_w + sl * BPT;
    auto sp = scales + (size_t)out_row * in_g + sl / STEP;
    auto bp = biases + (size_t)out_row * in_g + sl / STEP;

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
            auto xr = x + (size_t)r * IN_D + k + sl * VPT;
            {load_code}
        }}

        #pragma unroll
        for (int row = 0; row < 4; ++row) {{
            int src_r = min(row, last_row);
            auto wl = ws + (size_t)src_r * in_w;
            float sv = float(*(sp + (size_t)src_r * in_g));
            float bv = float(*(bp + (size_t)src_r * in_g));
            float acc[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.0f;
            {unpack_code}
            #pragma unroll
            for (int r = 0; r < R; ++r) {{
                res[r][row] += sv * acc[r] + sum_x[r] * bv;
            }}
        }}
        ws += (size_t(BLK) * BITS) / 8;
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
    kern = mx.fast.metal_kernel(
        name=f"g4_multi_qmv356_r{n_rows}_g{group_size}_b{bits}_v{vpt}",
        input_names=["w", "scales", "biases", "x"],
        output_names=["out"],
        header=_ADDRSPACE_CAST_HEADER,
        source=src,
    )
    _MULTI_ROW_QMV_356_KERNELS[key] = kern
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
    if bits not in (2, 3, 4, 5, 6, 8) or group_size not in (32, 64, 128):
        return None
    bsz, seq_len, in_d = (int(d) for d in x_3d.shape)
    n_rows = bsz * seq_len
    if not (2 <= n_rows <= 16):
        return None
    out_d = int(weight.shape[0])
    if out_d < 1 or in_d < group_size or in_d % group_size != 0:
        return None

    if n_rows > 8:
        x_flat = mx.contiguous(x_3d).reshape(n_rows, 1, in_d)
        mid = n_rows // 2
        y0 = try_multi_row_qmv_exact_bf16(
            x_flat[:mid], weight, scales, biases, group_size=group_size, bits=bits
        )
        y1 = try_multi_row_qmv_exact_bf16(
            x_flat[mid:], weight, scales, biases, group_size=group_size, bits=bits
        )
        if y0 is None or y1 is None:
            return None
        return mx.concatenate([y0, y1], axis=0).reshape(bsz, seq_len, out_d)

    if bits in (3, 5, 6):
        if int(weight.shape[1]) * 32 != in_d * bits or in_d % 256 != 0:
            return None
        vpt_fast = 16 if bits in (3, 5) else 8
        blk_fast = vpt_fast * 32
        if in_d % blk_fast == 0 and group_size >= vpt_fast:
            vpt = vpt_fast
        else:
            vpt = 8
        kern = _get_multi_row_qmv_356_kernel(n_rows, group_size, bits, vpt)
        rps, sgs = _qmv_356_tile(n_rows, bits)
        rows_per_tg = rps * sgs
        x_contig = mx.contiguous(x_3d).reshape(n_rows, in_d)
        ny = (out_d + rows_per_tg - 1) // rows_per_tg
        return kern(
            inputs=[weight, scales, biases, x_contig],
            output_shapes=[(bsz, seq_len, out_d)],
            output_dtypes=[mx.bfloat16],
            grid=(32, ny * sgs, 1),
            threadgroup=(32, sgs, 1),
        )[0]

    pf = 32 // bits
    if int(weight.shape[1]) * pf != in_d:
        return None

    ppt_fast = 1 if bits <= 2 else 2
    blk_fast = pf * ppt_fast * 32
    if in_d in (64, 128) and out_d % 8 == 0 and (in_d // 4) <= group_size and group_size % (in_d // 4) == 0 and (in_d // 4) >= pf:
        variant = "quad_stream" if n_rows >= 4 else "quad"
    elif in_d % blk_fast == 0 and group_size % (pf * ppt_fast) == 0:
        variant = "fast_stream" if n_rows >= 4 else "fast"
    elif group_size % pf == 0:
        variant = "plain_stream" if n_rows >= 4 else "plain"
    else:
        return None

    kern = _get_multi_row_qmv_kernel(n_rows, in_d, out_d, group_size, bits, variant)
    x_contig = mx.contiguous(x_3d).reshape(n_rows, in_d)
    if variant in ("quad", "quad_stream"):
        ny = (out_d + 63) // 64
        grid = (32, ny, 1)
        tg = (32, 1, 1)
    elif variant in ("fast_stream", "plain_stream"):
        ny = (out_d + 7) // 8
        grid = (32, ny * 4, 1)
        tg = (32, 4, 1)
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

    tm = 4 if n_rows <= 4 else (2 if n_rows <= 8 else 1)
    block_m = 4 * tm
    key = (n_rows, in_d, out_d)
    kern = _MULTI_ROW_GEMV_KERNELS.get(key)
    if kern is None:
        if n_rows <= 4:
            loop_body = """
        float vc[R][TN];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            auto xv = x + (size_t)r * IN_D + bn;
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) vc[r][tn] = float(xv[tn]);
        }
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            bfloat inter[TN];
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tn] = mat[(size_t)tm * IN_D + bn + tn];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                #pragma unroll
                for (int tn = 0; tn < TN; ++tn) {
                    res[r][tm] += float(inter[tn]) * vc[r][tn];
                }
            }
        }"""
        else:
            loop_body = """
        bfloat inter[TM][TN];
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            #pragma unroll
            for (int tn = 0; tn < TN; ++tn) inter[tm][tn] = mat[(size_t)tm * IN_D + bn + tn];
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            auto xv = x + (size_t)r * IN_D + bn;
            float v0 = float(xv[0]), v1 = float(xv[1]), v2 = float(xv[2]), v3 = float(xv[3]);
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                res[r][tm] += float(inter[tm][0]) * v0;
                res[r][tm] += float(inter[tm][1]) * v1;
                res[r][tm] += float(inter[tm][2]) * v2;
                res[r][tm] += float(inter[tm][3]) * v3;
            }
        }"""
        src = f"""
    constexpr int R = {n_rows};
    constexpr int IN_D = {in_d};
    constexpr int OUT_D = {out_d};
    constexpr int BM = 4, TM = {tm}, TN = 4;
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

    auto mat = w + (size_t)out_row * IN_D;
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
        {loop_body}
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
            name=f"g4_multi_gemv_r{n_rows}_tm{tm}_i{in_d}_o{out_d}",
            input_names=["w", "x"],
            output_names=["out"],
            source=src,
        )
        _MULTI_ROW_GEMV_KERNELS[key] = kern

    n_tgs = (out_d + block_m - 1) // block_m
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

    Reuse weights across rows on Metal for supported 2-, 3-, 4-, 5-, 6-, and 8-bit shapes.
    On CPU or for other MLX-supported configurations, run one native quantized matmul per row.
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
