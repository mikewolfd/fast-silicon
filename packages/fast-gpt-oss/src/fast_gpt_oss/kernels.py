"""Bare-Metal Metal 4 MPP & SIMD kernels for `openai/gpt-oss-20b` (`MXFP4` + Affine-Q4).

Composes `fast_shared.metal_mpp.HEADER_MPP` with exact E2M1 LUT unpacking and float32
E8M0 per-block scaling (avoiding half4 threadgroup overflow/underflow), Hydragen v2
split-prefix SDPA, 8Q:1KV packed SWA-128 prefill MMA, circular SWA-128 decode,
Batched YaRN RoPE, Zero-Sync Metal 4 Hybrid MoE (`MPP::matmul2d` hot tiles +
multi-column QMV cold tails), and fused `BF16` residual normalization.

All `mx.fast.metal_kernel(...)` compilations happen lazily inside `build_kernels()`
so importing this module on CPU or under unit tests executes zero GPU work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fast_shared.metal_mpp import HEADER_MPP

_E2M1_HELPERS = r"""
constant half kE2M1_LUT[16] = {
  0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
 -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

inline half4 unpack4_e2m1(uint packed16) {
  return half4(
    kE2M1_LUT[(packed16      ) & 0xFu],
    kE2M1_LUT[(packed16 >>  4) & 0xFu],
    kE2M1_LUT[(packed16 >>  8) & 0xFu],
    kE2M1_LUT[(packed16 >> 12) & 0xFu]
  );
}

inline float e8m0_to_float(uchar s) {
  // Exact IEEE-754 float32 for OCP MXFP4 E8M0 scale 2^(int(s) - 127) across s in [0..254].
  return (s == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(s) << 23);
}

template <typename T> inline const device uint* _goss_as_u32(const device T* p) { return (const device uint*)p; }
template <typename T> inline const constant uint* _goss_as_u32(const constant T* p) { return (const constant uint*)p; }
template <typename T> inline const device uint4* _goss_as_u32x4(const device T* p) { return (const device uint4*)p; }
template <typename T> inline const constant uint4* _goss_as_u32x4(const constant T* p) { return (const constant uint4*)p; }
"""


def build_metal_header() -> str:
    """Build the shared Metal 4 + simdgroup_matrix header composing `fast_shared.metal_mpp.HEADER_MPP`."""
    return (
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        + HEADER_MPP
        + _E2M1_HELPERS
    )


@dataclass(frozen=True)
class KernelSpec:
    """Geometry constants baked into compiled `gpt-oss` Metal kernels."""

    hidden_size: int = 2880
    intermediate_size: int = 2880
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 64
    num_local_experts: int = 32
    sliding_window: int = 128
    swiglu_limit: float = 7.0
    swiglu_alpha: float = 1.702
    moe_hot_threshold: int = 8

    def validate(self) -> None:
        if self.hidden_size % 64 != 0 or self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be a positive multiple of 64, got {self.hidden_size}")
        if self.intermediate_size % 32 != 0 or self.intermediate_size <= 0:
            raise ValueError(
                f"intermediate_size must be a positive multiple of 32, got {self.intermediate_size}"
            )
        if self.head_dim != 64:
            raise ValueError(f"Batched Metal MMA attention kernels require head_dim=64, got {self.head_dim}")
        if self.num_key_value_heads <= 0 or self.num_attention_heads != self.num_key_value_heads * 8:
            raise ValueError(
                f"Batched MMA attention kernels require GQA ratio 8 (n_q=8*n_kv), got n_q={self.num_attention_heads}, n_kv={self.num_key_value_heads}"
            )
        if not (1 <= self.num_local_experts <= 32):
            raise ValueError(f"num_local_experts must be in 1..32, got {self.num_local_experts}")
        if self.sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive, got {self.sliding_window}")
        if not (1 <= self.moe_hot_threshold <= 16):
            raise ValueError(f"moe_hot_threshold must be in 1..16, got {self.moe_hot_threshold}")


def render_kernel_sources(
    spec: KernelSpec,
    *,
    include_apple10_nax: bool = False,
) -> dict[str, dict[str, Any]]:
    """Render Metal kernel names, I/O signatures, header, and MSL sources for `spec`.

    Set `include_apple10_nax=True` on Apple10+ (M5+) hosts to also include exact-`bfloat`
    zero-`tg_x` `BK=64` `NAXTile` MXFP4 MoE kernels and Apple10 NAX `hydragen_p1_nax`.
    """
    spec.validate()
    H = spec.hidden_size
    D_FF = spec.intermediate_size
    N_Q = spec.num_attention_heads
    N_KV = spec.num_key_value_heads
    HD = spec.head_dim
    Q_DIM = N_Q * HD
    KV_DIM = N_KV * HD
    QKV_DIM = Q_DIM + 2 * KV_DIM
    NG_H = H // 32
    NG_D = D_FF // 32
    D_FF_2 = D_FF * 2
    N_EXP = spec.num_local_experts
    HOT_THRESH = spec.moe_hot_threshold
    TG_HALF_ELEMS = max(3840, HOT_THRESH * 480)
    COLD_REG_ROWS = min(4, HOT_THRESH)
    GU_S_TG_ELEMS = max(64, 4 * 2 * 2 * HOT_THRESH)
    DN_S_TG_ELEMS = max(64, 4 * 4 * HOT_THRESH)
    LIMIT = f"{float(spec.swiglu_limit):.6f}f"
    ALPHA = f"{float(spec.swiglu_alpha):.6f}f"
    HOT_X_GU = D_FF // 32
    HOT_X_DN = H // 64

    def _nested_r_guard(n_rows: int, body_fn: Any, indent: str) -> str:
        """Emit uniform nested `if (r < m_cnt)` chain over compile-time `r` (0 B spill, early exit)."""
        out_lines: list[str] = []
        for r in range(n_rows):
            pad = indent + "  " * r
            out_lines.append(f"{pad}if ({r}u < m_cnt) {{")
            for ln in body_fn(r).splitlines():
                out_lines.append(f"{pad}  {ln}")
        for r in range(n_rows - 1, -1, -1):
            pad = indent + "  " * r
            out_lines.append(f"{pad}}}")
        return "\n".join(out_lines)

    gu_reg_decls = "\n".join(
        f"    float ag_{c}_{r} = 0.0f, au_{c}_{r} = 0.0f;"
        for c in range(2)
        for r in range(COLD_REG_ROWS)
    )
    gu_cold_cols: list[str] = []
    for c in range(2):
        r_reg = _nested_r_guard(
            COLD_REG_ROWS,
            lambda r, c=c: (
                f"const threadgroup half4* xp = (const threadgroup half4*)(Xs + {r}u * 480u + k_loc);\n"
                f"float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);\n"
                f"ag_{c}_{r} += (dot(x0, float4(wg_h0)) + dot(x1, float4(wg_h1)) + dot(x2, float4(wg_h2)) + dot(x3, float4(wg_h3))) * fg;\n"
                f"au_{c}_{r} += (dot(x0, float4(wu_h0)) + dot(x1, float4(wu_h1)) + dot(x2, float4(wu_h2)) + dot(x3, float4(wu_h3))) * fu;"
            ),
            "            ",
        )
        gu_cold_cols.append(
            f"""        {{
          uint col = col0 + {c}u;
          if (col < {D_FF}u) {{
            size_t gwi = ((size_t)e * {D_FF_2}u + col) * {NG_H}u + g;
            size_t uwi = gwi + (size_t){D_FF}u * {NG_H}u;
            uint4 wg4 = Wgu4[gwi];
            uint4 wu4 = Wgu4[uwi];
            uint2 wg2 = (h_loc == 0u) ? uint2(wg4.x, wg4.y) : uint2(wg4.z, wg4.w);
            uint2 wu2 = (h_loc == 0u) ? uint2(wu4.x, wu4.y) : uint2(wu4.z, wu4.w);
            float fg = e8m0_to_float(Sgu[gwi]);
            float fu = e8m0_to_float(Sgu[uwi]);
            half4 wg_h0 = unpack4_e2m1(wg2.x & 0xFFFFu);
            half4 wg_h1 = unpack4_e2m1(wg2.x >> 16);
            half4 wg_h2 = unpack4_e2m1(wg2.y & 0xFFFFu);
            half4 wg_h3 = unpack4_e2m1(wg2.y >> 16);
            half4 wu_h0 = unpack4_e2m1(wu2.x & 0xFFFFu);
            half4 wu_h1 = unpack4_e2m1(wu2.x >> 16);
            half4 wu_h2 = unpack4_e2m1(wu2.y & 0xFFFFu);
            half4 wu_h3 = unpack4_e2m1(wu2.y >> 16);
{r_reg}
          }}
        }}"""
        )
    gu_cold_body = "\n".join(gu_cold_cols)
    gu_cold_epis: list[str] = []
    for c in range(2):
        r_epi = _nested_r_guard(
            COLD_REG_ROWS,
            lambda r, c=c: (
                f"float gs = simd_sum(ag_{c}_{r});\n"
                f"float us = simd_sum(au_{c}_{r});\n"
                f"if (lane == 0u) {{\n"
                f"  float gv = min(gs + bgv, {LIMIT});\n"
                f"  float uv = clamp(us + buv, -{LIMIT}, {LIMIT});\n"
                f"  MidOut[(size_t)(m_start + {r}u) * {D_FF}u + col] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));\n"
                f"}}"
            ),
            "        ",
        )
        gu_cold_epis.append(
            f"""    {{
      uint col = col0 + {c}u;
      if (col < {D_FF}u) {{
        float bgv = (lane == 0u) ? float(Bgu[(size_t)e * {D_FF_2}u + col]) : 0.0f;
        float buv = (lane == 0u) ? float(Bgu[(size_t)e * {D_FF_2}u + {D_FF}u + col]) : 0.0f;
{r_epi}
      }}
    }}"""
        )
    gu_cold_epilogue = "\n".join(gu_cold_epis)

    dn_reg_decls = "\n".join(
        f"    float acc_{c}_{r} = 0.0f;"
        for c in range(4)
        for r in range(COLD_REG_ROWS)
    )
    dn_cold_cols: list[str] = []
    for c in range(4):
        r_reg = _nested_r_guard(
            COLD_REG_ROWS,
            lambda r, c=c: (
                f"const threadgroup half4* xp = (const threadgroup half4*)(Xs + {r}u * 480u + k_loc);\n"
                f"float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);\n"
                f"acc_{c}_{r} += (dot(x0, wdf0) + dot(x1, wdf1) + dot(x2, wdf2) + dot(x3, wdf3)) * fd;"
            ),
            "            ",
        )
        dn_cold_cols.append(
            f"""        {{
          uint col = col0 + {c}u;
          if (col < {H}u) {{
            size_t wi = ((size_t)e * {H}u + col) * {NG_D}u + g;
            uint4 wd4 = Wd4[wi];
            uint2 wd2 = (h_loc == 0u) ? uint2(wd4.x, wd4.y) : uint2(wd4.z, wd4.w);
            float fd = e8m0_to_float(Sd[wi]);
            float4 wdf0 = float4(unpack4_e2m1(wd2.x & 0xFFFFu));
            float4 wdf1 = float4(unpack4_e2m1(wd2.x >> 16));
            float4 wdf2 = float4(unpack4_e2m1(wd2.y & 0xFFFFu));
            float4 wdf3 = float4(unpack4_e2m1(wd2.y >> 16));
{r_reg}
          }}
        }}"""
        )
    dn_cold_body = "\n".join(dn_cold_cols)
    dn_cold_epis: list[str] = []
    for c in range(4):
        r_epi = _nested_r_guard(
            COLD_REG_ROWS,
            lambda r, c=c: (
                f"float ds = simd_sum(acc_{c}_{r});\n"
                f"if (lane == 0u) {{\n"
                f"  float val = (ds + bdv) * float(RWeights[m_start + {r}u]);\n"
                f"  uint slot = SlotIdx[m_start + {r}u];\n"
                f"  YSlots[(size_t)slot * {H}u + col] = val;\n"
                f"}}"
            ),
            "        ",
        )
        dn_cold_epis.append(
            f"""    {{
      uint col = col0 + {c}u;
      if (col < {H}u) {{
        float bdv = (lane == 0u) ? float(Bd[(size_t)e * {H}u + col]) : 0.0f;
{r_epi}
      }}
    }}"""
        )
    dn_cold_epilogue = "\n".join(dn_cold_epis)

    hdr = build_metal_header()

    sources: dict[str, dict[str, Any]] = {
        "rmsnorm_bf16_to_f16": {
            "input_names": ["X", "W", "Params"],
            "output_names": ["Out"],
            "header": hdr,
            "source": f"""
uint row = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
uint sg  = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;

const device bfloat16_t* xp = X + (size_t)row * {H}u;
float ss = 0.0f;
{{
#pragma clang fp reassociate(off)
for (uint i = tid; i < {H}u; i += 128u) {{
  float v = float(xp[i]);
  ss += v * v;
}}
}}
float ws = simd_sum(ss);
threadgroup float tg_s[4];
if (lane == 0u) tg_s[sg] = ws;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot = tg_s[0] + tg_s[1] + tg_s[2] + tg_s[3];
float inv = rsqrt(tot * (1.0f / {float(H):.1f}f) + Params[0]);

device half* op = Out + (size_t)row * {H}u;
for (uint i = tid; i < {H}u; i += 128u) {{
  op[i] = half(float(xp[i]) * inv * float(W[i]));
}}
""",
        },
        "rmsnorm_bf16_to_f16_f32": {
            "input_names": ["X", "W", "Params"],
            "output_names": ["OutF16", "OutF32"],
            "header": hdr,
            "source": f"""
uint row = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
uint sg  = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;

const device bfloat16_t* xp = X + (size_t)row * {H}u;
float ss = 0.0f;
{{
#pragma clang fp reassociate(off)
for (uint i = tid; i < {H}u; i += 128u) {{
  float v = float(xp[i]);
  ss += v * v;
}}
}}
float ws = simd_sum(ss);
threadgroup float tg_s[4];
if (lane == 0u) tg_s[sg] = ws;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot = tg_s[0] + tg_s[1] + tg_s[2] + tg_s[3];
float inv = rsqrt(tot * (1.0f / {float(H):.1f}f) + Params[0]);

device half* op16 = OutF16 + (size_t)row * {H}u;
device float* op32 = OutF32 + (size_t)row * {H}u;
for (uint i = tid; i < {H}u; i += 128u) {{
  float val = float(xp[i]) * inv * float(W[i]);
  op16[i] = half(val);
  op32[i] = val;
}}
""",
        },
        "rmsnorm_bf16_to_bf16_f32": {
            "input_names": ["X", "W", "Params"],
            "output_names": ["OutBF16", "OutF32"],
            "header": hdr,
            "source": f"""
uint row = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
uint sg  = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;

size_t base = (size_t)row * {H}u;
float ss = 0.0f;
{{
#pragma clang fp reassociate(off)
for (uint i = tid; i < {H}u; i += 128u) {{
  float v = float(X[base + i]);
  ss += v * v;
}}
}}
float ws = simd_sum(ss);
threadgroup float tg_s[4];
if (lane == 0u) tg_s[sg] = ws;
threadgroup_barrier(mem_flags::mem_threadgroup);
float tot = tg_s[0] + tg_s[1] + tg_s[2] + tg_s[3];
float inv = rsqrt(tot * (1.0f / {float(H):.1f}f) + float(Params[0]));

for (uint i = tid; i < {H}u; i += 128u) {{
  float val = float(X[base + i]) * inv * float(W[i]);
  OutBF16[base + i] = bfloat16_t(val);
  OutF32[base + i] = val;
}}
""",
        },
        "yarn_rope_split_b": {
            "input_names": ["QKV", "Pos", "Freqs", "MScale"],
            "output_names": ["Q", "K", "V"],
            "header": hdr,
            "source": f"""
const uint h = threadgroup_position_in_grid.x;
const uint b = threadgroup_position_in_grid.y;
const uint d = thread_index_in_simdgroup;

const float mscale = MScale[0];
const float theta = float(Pos[b]) / Freqs[d];
float s, c;
s = sincos(theta, c);

const device half* base_qkv = QKV + (size_t)b * {QKV_DIM}u;
if (h < {N_Q}u) {{
  const device half* qp = base_qkv + h * 64u;
  float x0 = float(qp[d]) * mscale;
  float x1 = float(qp[d + 32u]) * mscale;
  device half* qout = Q + ((size_t)b * {N_Q}u + h) * 64u;
  qout[d]       = half(x0 * c - x1 * s);
  qout[d + 32u] = half(x0 * s + x1 * c);
}} else {{
  uint hk = h - {N_Q}u;
  const device half* kp = base_qkv + {Q_DIM}u + hk * 64u;
  float x0 = float(kp[d]) * mscale;
  float x1 = float(kp[d + 32u]) * mscale;
  device half* kout = K + ((size_t)b * {N_KV}u + hk) * 64u;
  kout[d]       = half(x0 * c - x1 * s);
  kout[d + 32u] = half(x0 * s + x1 * c);

  const device half* vp = base_qkv + {Q_DIM + KV_DIM}u + hk * 64u;
  device half* vout = V + ((size_t)b * {N_KV}u + hk) * 64u;
  vout[d]       = vp[d];
  vout[d + 32u] = vp[d + 32u];
}}
""",
        },
        "hydragen_p1_mma": {
            "input_names": ["Q", "K_sys", "V_sys", "Params"],
            "output_names": ["O_sys", "LSE_sys"],
            "header": hdr,
            "source": f"""
const uint B     = Params[0];
const uint L_sys = Params[1];
const float scale = as_type<float>(Params[2]);
const uint hkv   = threadgroup_position_in_grid.y;
const uint b     = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
const uint tid_tg = thread_index_in_threadgroup;
const uint sg_id = simdgroup_index_in_threadgroup;
const uint lane  = thread_index_in_simdgroup;
const bool b_valid = (b < B);

constexpr uint LD_KV = 72u;
constexpr uint LD_S  = 40u;
threadgroup half  Ks[32u * LD_KV];
threadgroup half  Vs[32u * LD_KV];
threadgroup float Sw[4u][8u * LD_S];
threadgroup half  Pw[4u][8u * LD_S];

threadgroup half* Qs_all = (threadgroup half*)Sw;
threadgroup half* Qw = Qs_all + sg_id * (8u * LD_KV);
if (b_valid) {{
  const device half* q_ptr = Q + ((size_t)b * {N_Q}u + hkv * 8u) * 64u;
  for (uint i = lane; i < 64u; i += 32u) {{
    uint r = i >> 3;
    uint c = (i & 7u) << 3;
    *(threadgroup uint4*)(Qw + r * LD_KV + c) = *(const device uint4*)(q_ptr + r * 64u + c);
  }}
}}
simdgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_half8x8 qMat[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {{
  simdgroup_load(qMat[k], Qw + k * 8u, LD_KV, ulong2(0, 0), false);
}}
threadgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_float8x8 oMat[8];
#pragma unroll
for (int k = 0; k < 8; ++k) oMat[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

float row_m[8], row_l[8];
#pragma unroll
for (int r = 0; r < 8; ++r) {{ row_m[r] = -1e30f; row_l[r] = 0.0f; }}

const size_t kv_base = (size_t)hkv * L_sys * 64u;

for (uint t0 = 0; t0 < L_sys; t0 += 32u) {{
  uint valid_t = min(32u, L_sys - t0);
  for (uint idx = tid_tg; idx < 256u; idx += 128u) {{
    uint r = idx >> 3;
    uint c = (idx & 7u) << 3;
    if (r < valid_t) {{
      size_t off = kv_base + (size_t)(t0 + r) * 64u + c;
      *(threadgroup uint4*)(Ks + r * LD_KV + c) = *(const device uint4*)(K_sys + off);
      *(threadgroup uint4*)(Vs + r * LD_KV + c) = *(const device uint4*)(V_sys + off);
    }} else {{
      *(threadgroup uint4*)(Ks + r * LD_KV + c) = uint4(0u);
      *(threadgroup uint4*)(Vs + r * LD_KV + c) = uint4(0u);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float* sw = Sw[sg_id];
  threadgroup half*  pw = Pw[sg_id];
  #pragma unroll
  for (int jb = 0; jb < 4; ++jb) {{
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {{
      simdgroup_half8x8 kMat;
      simdgroup_load(kMat, Ks + (jb * 8u) * LD_KV + k * 8u, LD_KV, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, qMat[k], kMat, acc);
    }}
    simdgroup_store(acc, sw + jb * 8u, LD_S, ulong2(0, 0), false);
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);

  bool col_valid = (lane < valid_t);
  #pragma unroll
  for (int r = 0; r < 8; ++r) {{
    float v = col_valid ? (sw[r * LD_S + lane] * scale) : -1e30f;
    float blk_m = simd_max(v);
    float new_m = max(row_m[r], blk_m);
    float alpha = (row_l[r] > 0.0f) ? exp(row_m[r] - new_m) : 1.0f;
    float p = col_valid ? exp(v - new_m) : 0.0f;
    float blk_l = simd_sum(p);
    pw[r * LD_S + lane] = half(p);
    row_l[r] = row_l[r] * alpha + blk_l;
    sw[r * LD_S + 32u] = alpha;
    row_m[r] = new_m;
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);

  {{
    float a_row[8];
    if (lane < 8u) {{
      #pragma unroll
      for (int r = 0; r < 8; ++r) a_row[r] = sw[r * LD_S + 32u];
    }}
    float my_alpha = (lane < 8u) ? a_row[lane] : 1.0f;
    float alphas[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) alphas[r] = simd_shuffle(my_alpha, r);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {{
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) {{
        simdgroup_store(oMat[half_idx * 4 + kb], sw + kb * 8u, LD_S, ulong2(0, 0), false);
      }}
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (int r = 0; r < 8; ++r) sw[r * LD_S + lane] *= alphas[r];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) {{
        simdgroup_load(oMat[half_idx * 4 + kb], sw + kb * 8u, LD_S, ulong2(0, 0), false);
      }}
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  #pragma unroll
  for (int jb = 0; jb < 4; ++jb) {{
    simdgroup_half8x8 pMat;
    simdgroup_load(pMat, pw + jb * 8u, LD_S, ulong2(0, 0), false);
    #pragma unroll
    for (int kc = 0; kc < 8; ++kc) {{
      simdgroup_half8x8 vMat;
      simdgroup_load(vMat, Vs + (jb * 8u) * LD_KV + kc * 8u, LD_KV, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(oMat[kc], pMat, vMat, oMat[kc]);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}

threadgroup float* sw = Sw[sg_id];
if (b_valid) {{
  device float* lse_ptr = LSE_sys + (size_t)b * {N_Q}u + hkv * 8u;
  if (lane < 8u) lse_ptr[lane] = row_m[lane] + log(max(row_l[lane], 1e-30f));
}}
#pragma unroll
for (int half_idx = 0; half_idx < 2; ++half_idx) {{
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {{
    simdgroup_store(oMat[half_idx * 4 + kb], sw + kb * 8u, LD_S, ulong2(0, 0), false);
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (b_valid) {{
    device half* o_ptr = O_sys + ((size_t)b * {N_Q}u + hkv * 8u) * 64u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {{
      float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
      o_ptr[r * 64u + half_idx * 32u + lane] = half(sw[r * LD_S + lane] * inv_l);
    }}
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
}}
""",
        },
        "hydragen_p2_varlen": {
            "input_names": ["Q", "K_suf", "V_suf", "O_sys", "LSE_sys", "Sinks", "SufLens", "Params"],
            # Params: [Cap, SufMax, DecCnt, float_as_uint(scale), HasSys]
            "output_names": ["Out"],
            "header": hdr,
            "source": f"""
const uint b      = threadgroup_position_in_grid.x;
const uint hkv    = threadgroup_position_in_grid.y;
const uint sg_id  = simdgroup_index_in_threadgroup;
const uint lane   = thread_index_in_simdgroup;
const uint Cap    = Params[0];
const uint SufMax = Params[1];
const uint DecCnt = Params[2];
const float scale = as_type<float>(Params[3]);
const uint HasSys = Params[4];
const uint suf_len = SufLens[b];
const uint qh_base = hkv * 8u;

const device half* q_ptr = Q + ((size_t)b * {N_Q}u + qh_base) * 64u + lane * 2u;
float2 q_reg[8];
#pragma unroll
for (int h = 0; h < 8; ++h) {{
  q_reg[h] = float2(*(const device half2*)(q_ptr + h * 64u)) * scale;
}}

float  m_sg[8], l_sg[8];
float2 o_sg[8];
#pragma unroll
for (int h = 0; h < 8; ++h) {{ m_sg[h] = -1e30f; l_sg[h] = 0.0f; o_sg[h] = float2(0.0f); }}

const size_t kv_base = ((size_t)b * {N_KV}u + hkv) * Cap * 64u + lane * 2u;
const device half* Kp = K_suf + kv_base;
const device half* Vp = V_suf + kv_base;

for (uint t = sg_id; t < suf_len; t += 4u) {{
  float2 kf = float2(*(const device half2*)(Kp + (size_t)t * 64u));
  float2 vf = float2(*(const device half2*)(Vp + (size_t)t * 64u));
  float sc[8];
  #pragma unroll
  for (int h = 0; h < 8; ++h) sc[h] = simd_sum(dot(q_reg[h], kf));
  #pragma unroll
  for (int h = 0; h < 8; ++h) {{
    float s = sc[h];
    float nm = max(m_sg[h], s);
    float al = (l_sg[h] > 0.0f) ? exp(m_sg[h] - nm) : 1.0f;
    float w = exp(s - nm);
    m_sg[h] = nm;
    l_sg[h] = l_sg[h] * al + w;
    o_sg[h] = o_sg[h] * al + w * vf;
  }}
}}
for (uint dt = sg_id; dt < DecCnt; dt += 4u) {{
  uint t = SufMax + dt;
  float2 kf = float2(*(const device half2*)(Kp + (size_t)t * 64u));
  float2 vf = float2(*(const device half2*)(Vp + (size_t)t * 64u));
  float sc[8];
  #pragma unroll
  for (int h = 0; h < 8; ++h) sc[h] = simd_sum(dot(q_reg[h], kf));
  #pragma unroll
  for (int h = 0; h < 8; ++h) {{
    float s = sc[h];
    float nm = max(m_sg[h], s);
    float al = (l_sg[h] > 0.0f) ? exp(m_sg[h] - nm) : 1.0f;
    float w = exp(s - nm);
    m_sg[h] = nm;
    l_sg[h] = l_sg[h] * al + w;
    o_sg[h] = o_sg[h] * al + w * vf;
  }}
}}

threadgroup float  M_tg[4u][8u];
threadgroup float  L_tg[4u][8u];
threadgroup float2 O_tg[4u][8u * 32u];
if (lane < 8u) {{ M_tg[sg_id][lane] = m_sg[lane]; L_tg[sg_id][lane] = l_sg[lane]; }}
#pragma unroll
for (int h = 0; h < 8; ++h) O_tg[sg_id][h * 32u + lane] = o_sg[h];
threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
for (int dh = 0; dh < 2; ++dh) {{
  uint h = sg_id * 2u + dh;
  float lse_sys = (HasSys != 0u) ? LSE_sys[(size_t)b * {N_Q}u + qh_base + h] : -1e30f;
  float sink_v  = Sinks[qh_base + h];

  float m0 = M_tg[0][h], l0 = L_tg[0][h];
  float m1 = M_tg[1][h], l1 = L_tg[1][h];
  float m2 = M_tg[2][h], l2 = L_tg[2][h];
  float m3 = M_tg[3][h], l3 = L_tg[3][h];

  float m_max = max(max(max(m0, m1), max(m2, m3)), max(lse_sys, sink_v));
  float w0 = (l0 > 0.0f) ? exp(m0 - m_max) : 0.0f;
  float w1 = (l1 > 0.0f) ? exp(m1 - m_max) : 0.0f;
  float w2 = (l2 > 0.0f) ? exp(m2 - m_max) : 0.0f;
  float w3 = (l3 > 0.0f) ? exp(m3 - m_max) : 0.0f;
  float ws = (HasSys != 0u) ? exp(lse_sys - m_max) : 0.0f;
  float wk = exp(sink_v  - m_max);

  float inv_l = 1.0f / (l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3 + ws + wk);
  float2 acc = O_tg[0][h * 32u + lane] * w0 + O_tg[1][h * 32u + lane] * w1 +
               O_tg[2][h * 32u + lane] * w2 + O_tg[3][h * 32u + lane] * w3;
  if (HasSys != 0u) {{
    half2 osys_h = *(const device half2*)(O_sys + ((size_t)b * {N_Q}u + qh_base + h) * 64u + lane * 2u);
    acc += float2(osys_h) * ws;
  }}
  *(device half2*)(Out + ((size_t)b * {N_Q}u + qh_base + h) * 64u + lane * 2u) = half2(acc * inv_l);
}}
""",
        },
        "swa128_decode": {
            "input_names": ["Q", "K_swa", "V_swa", "Sinks", "SwaInitLens", "Params"],
            # Params: [Cap(swa), EndMod((swa_write+1)%Cap), DecCnt, float_as_uint(scale)]
            "output_names": ["Out"],
            "header": hdr,
            "source": f"""
const uint b      = threadgroup_position_in_grid.x;
const uint hkv    = threadgroup_position_in_grid.y;
const uint sg_id  = simdgroup_index_in_threadgroup;
const uint lane   = thread_index_in_simdgroup;
const uint Cap    = Params[0];
const uint EndMod = Params[1];
const uint DecCnt = Params[2];
const float scale = as_type<float>(Params[3]);
const uint VLen   = min(Cap, SwaInitLens[b] + DecCnt + 1u);
const uint qh_base = hkv * 8u;

const device half* q_ptr = Q + ((size_t)b * {N_Q}u + qh_base) * 64u + lane * 2u;
float2 q_reg[8];
#pragma unroll
for (int h = 0; h < 8; ++h) q_reg[h] = float2(*(const device half2*)(q_ptr + h * 64u)) * scale;

float m_sg[8], l_sg[8];
float2 o_sg[8];
#pragma unroll
for (int h = 0; h < 8; ++h) {{ m_sg[h] = -1e30f; l_sg[h] = 0.0f; o_sg[h] = float2(0.0f); }}

const size_t kv_base = ((size_t)b * {N_KV}u + hkv) * Cap * 64u + lane * 2u;
const device half* Kp = K_swa + kv_base;
const device half* Vp = V_swa + kv_base;

if (VLen == Cap) {{
  for (uint t = sg_id; t < Cap; t += 4u) {{
    float2 kf = float2(*(const device half2*)(Kp + (size_t)t * 64u));
    float2 vf = float2(*(const device half2*)(Vp + (size_t)t * 64u));
    float sc[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) sc[h] = simd_sum(dot(q_reg[h], kf));
    #pragma unroll
    for (int h = 0; h < 8; ++h) {{
      float s = sc[h];
      float nm = max(m_sg[h], s);
      float al = (l_sg[h] > 0.0f) ? exp(m_sg[h] - nm) : 1.0f;
      float w = exp(s - nm);
      m_sg[h] = nm;
      l_sg[h] = l_sg[h] * al + w;
      o_sg[h] = o_sg[h] * al + w * vf;
    }}
  }}
}} else {{
  uint start = (EndMod >= VLen) ? (EndMod - VLen) : (Cap + EndMod - VLen);
  for (uint t = sg_id; t < VLen; t += 4u) {{
    uint slot = start + t;
    if (slot >= Cap) slot -= Cap;
    float2 kf = float2(*(const device half2*)(Kp + (size_t)slot * 64u));
    float2 vf = float2(*(const device half2*)(Vp + (size_t)slot * 64u));
    float sc[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) sc[h] = simd_sum(dot(q_reg[h], kf));
    #pragma unroll
    for (int h = 0; h < 8; ++h) {{
      float s = sc[h];
      float nm = max(m_sg[h], s);
      float al = (l_sg[h] > 0.0f) ? exp(m_sg[h] - nm) : 1.0f;
      float w = exp(s - nm);
      m_sg[h] = nm;
      l_sg[h] = l_sg[h] * al + w;
      o_sg[h] = o_sg[h] * al + w * vf;
    }}
  }}
}}

threadgroup float  M_tg[4u][8u];
threadgroup float  L_tg[4u][8u];
threadgroup float2 O_tg[4u][8u * 32u];
if (lane < 8u) {{ M_tg[sg_id][lane] = m_sg[lane]; L_tg[sg_id][lane] = l_sg[lane]; }}
#pragma unroll
for (int h = 0; h < 8; ++h) O_tg[sg_id][h * 32u + lane] = o_sg[h];
threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
for (int dh = 0; dh < 2; ++dh) {{
  uint h = sg_id * 2u + dh;
  float sink_v = Sinks[qh_base + h];
  float m0 = M_tg[0][h], l0 = L_tg[0][h];
  float m1 = M_tg[1][h], l1 = L_tg[1][h];
  float m2 = M_tg[2][h], l2 = L_tg[2][h];
  float m3 = M_tg[3][h], l3 = L_tg[3][h];

  float m_max = max(max(max(m0, m1), max(m2, m3)), sink_v);
  float w0 = (l0 > 0.0f) ? exp(m0 - m_max) : 0.0f;
  float w1 = (l1 > 0.0f) ? exp(m1 - m_max) : 0.0f;
  float w2 = (l2 > 0.0f) ? exp(m2 - m_max) : 0.0f;
  float w3 = (l3 > 0.0f) ? exp(m3 - m_max) : 0.0f;
  float wk = exp(sink_v - m_max);
  float inv_l = 1.0f / (l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3 + wk);

  float2 acc = O_tg[0][h * 32u + lane] * w0 + O_tg[1][h * 32u + lane] * w1 +
               O_tg[2][h * 32u + lane] * w2 + O_tg[3][h * 32u + lane] * w3;
  *(device half2*)(Out + ((size_t)b * {N_Q}u + qh_base + h) * 64u + lane * 2u) = half2(acc * inv_l);
}}
""",
        },
        "swa128_prefill_mma": {
            "input_names": ["Q", "K", "V", "Sinks", "Params"],
            "output_names": ["Out"],
            "header": hdr,
            "source": f"""
// 8Q:1KV GQA-packed SWA prefill MMA: 8 simdgroups (256 threads) share one Ks/Vs tile per hkv
// across all 8 query heads (`hq = hkv * 8 + sg_id`) for `8` query tokens (`q_blk .. q_blk + 7`).
const uint L_q    = Params[0];
const uint L_kv   = Params[1];
const uint Offset = Params[2];
const uint Window = Params[3];
const float Scale = as_type<float>(Params[4]);

const uint q_blk  = threadgroup_position_in_grid.x * 8u;
const uint hkv    = threadgroup_position_in_grid.y;
const uint b      = threadgroup_position_in_grid.z;
const uint tid_tg = thread_index_in_threadgroup;
const uint sg_id  = simdgroup_index_in_threadgroup;
const uint lane   = thread_index_in_simdgroup;
const uint hq     = hkv * 8u + sg_id;

constexpr uint LD_KV = 72u;
constexpr uint LD_S  = 40u;
threadgroup half  Ks[32u * LD_KV];
threadgroup half  Vs[32u * LD_KV];
threadgroup float Sw[8u][8u * LD_S];
threadgroup half  Pw[8u][8u * LD_S];

threadgroup half* Qs_all = (threadgroup half*)Sw;
threadgroup half* Qw = Qs_all + sg_id * (8u * LD_KV);

const device half* q_ptr = Q + (((size_t)b * {N_Q}u + hq) * L_q) * 64u;
for (uint i = lane; i < 64u; i += 32u) {{
  uint r = i >> 3;
  uint c = (i & 7u) << 3;
  uint qi = q_blk + r;
  if (qi < L_q) *(threadgroup uint4*)(Qw + r * LD_KV + c) = *(const device uint4*)(q_ptr + (size_t)qi * 64u + c);
  else *(threadgroup uint4*)(Qw + r * LD_KV + c) = uint4(0u);
}}
simdgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_half8x8 qMat[8];
#pragma unroll
for (int k = 0; k < 8; ++k) simdgroup_load(qMat[k], Qw + k * 8u, LD_KV, ulong2(0, 0), false);
threadgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_float8x8 oMat[8];
#pragma unroll
for (int k = 0; k < 8; ++k) oMat[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

float row_m[8], row_l[8];
#pragma unroll
for (int r = 0; r < 8; ++r) {{ row_m[r] = -1e30f; row_l[r] = 0.0f; }}

int min_q_abs = (int)(Offset + q_blk);
int max_q_abs = (int)(Offset + min(L_q, q_blk + 8u) - 1u);
int t_min = max(0, min_q_abs - (int)(Window - 1u));
int t_max = min((int)L_kv - 1, max_q_abs);
uint t_start = (uint)(t_min & ~31);
uint t_end   = (uint)(t_max + 1);

const size_t kv_base = ((size_t)b * {N_KV}u + hkv) * L_kv * 64u;
const uint kv_r = tid_tg >> 3;
const uint kv_c = (tid_tg & 7u) << 3;

for (uint t0 = t_start; t0 < t_end; t0 += 32u) {{
  uint valid_t = min(32u, L_kv - t0);
  if (kv_r < valid_t) {{
    size_t off = kv_base + (size_t)(t0 + kv_r) * 64u + kv_c;
    *(threadgroup uint4*)(Ks + kv_r * LD_KV + kv_c) = *(const device uint4*)(K + off);
    *(threadgroup uint4*)(Vs + kv_r * LD_KV + kv_c) = *(const device uint4*)(V + off);
  }} else {{
    *(threadgroup uint4*)(Ks + kv_r * LD_KV + kv_c) = uint4(0u);
    *(threadgroup uint4*)(Vs + kv_r * LD_KV + kv_c) = uint4(0u);
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float* sw = Sw[sg_id];
  threadgroup half*  pw = Pw[sg_id];
  #pragma unroll
  for (int jb = 0; jb < 4; ++jb) {{
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {{
      simdgroup_half8x8 kMat;
      simdgroup_load(kMat, Ks + (jb * 8u) * LD_KV + k * 8u, LD_KV, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, qMat[k], kMat, acc);
    }}
    simdgroup_store(acc, sw + jb * 8u, LD_S, ulong2(0, 0), false);
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);

  uint key_pos = t0 + lane;
  #pragma unroll
  for (int r = 0; r < 8; ++r) {{
    uint qi = q_blk + (uint)r;
    int q_abs = (int)(Offset + qi);
    int delta = q_abs - (int)key_pos;
    bool valid = (qi < L_q) && (lane < valid_t) && (delta >= 0) && (delta < (int)Window);
    float v = valid ? (sw[r * LD_S + lane] * Scale) : -1e30f;
    float blk_m = simd_max(v);
    float new_m = max(row_m[r], blk_m);
    float alpha = (row_l[r] > 0.0f) ? exp(row_m[r] - new_m) : 1.0f;
    float p = valid ? exp(v - new_m) : 0.0f;
    float blk_l = simd_sum(p);
    pw[r * LD_S + lane] = half(p);
    row_l[r] = row_l[r] * alpha + blk_l;
    sw[r * LD_S + 32u] = alpha;
    row_m[r] = new_m;
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);

  {{
    float a_row[8];
    if (lane < 8u) {{
      #pragma unroll
      for (int r = 0; r < 8; ++r) a_row[r] = sw[r * LD_S + 32u];
    }}
    float my_alpha = (lane < 8u) ? a_row[lane] : 1.0f;
    float alphas[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) alphas[r] = simd_shuffle(my_alpha, r);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {{
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) simdgroup_store(oMat[half_idx * 4 + kb], sw + kb * 8u, LD_S, ulong2(0, 0), false);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (int r = 0; r < 8; ++r) sw[r * LD_S + lane] *= alphas[r];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) simdgroup_load(oMat[half_idx * 4 + kb], sw + kb * 8u, LD_S, ulong2(0, 0), false);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  #pragma unroll
  for (int jb = 0; jb < 4; ++jb) {{
    simdgroup_half8x8 pMat;
    simdgroup_load(pMat, pw + jb * 8u, LD_S, ulong2(0, 0), false);
    #pragma unroll
    for (int kc = 0; kc < 8; ++kc) {{
      simdgroup_half8x8 vMat;
      simdgroup_load(vMat, Vs + (jb * 8u) * LD_KV + kc * 8u, LD_KV, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(oMat[kc], pMat, vMat, oMat[kc]);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}

const float sink_v = Sinks[hq];
float inv_l[8], sink_scale[8];
#pragma unroll
for (int r = 0; r < 8; ++r) {{
  float nm = max(row_m[r], sink_v);
  float al = (row_l[r] > 0.0f) ? exp(row_m[r] - nm) : 0.0f;
  float wk = exp(sink_v - nm);
  sink_scale[r] = al;
  inv_l[r] = 1.0f / (row_l[r] * al + wk);
}}

threadgroup float* sw = Sw[sg_id];
device half* out_ptr = Out + (((size_t)b * {N_Q}u + hq) * L_q) * 64u;
#pragma unroll
for (int half_idx = 0; half_idx < 2; ++half_idx) {{
  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) simdgroup_store(oMat[half_idx * 4 + kb], sw + kb * 8u, LD_S, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int r = 0; r < 8; ++r) {{
    uint qi = q_blk + (uint)r;
    if (qi < L_q) out_ptr[(size_t)qi * 64u + half_idx * 32u + lane] = half(sw[r * LD_S + lane] * sink_scale[r] * inv_l[r]);
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
}}
""",
        },
        "moe_build_tiles": {
            "input_names": ["Inds", "Scores", "NTokArr"],
            "output_names": ["TokIdx", "SlotIdx", "RWeights", "HotMeta", "ColdMeta", "MetaCounts"],
            "header": hdr,
            "source": f"""
uint lane = thread_index_in_simdgroup;
uint M = NTokArr[0];
uint N = M * 4u;

threadgroup uint cnts[32];
threadgroup uint offs[32];
cnts[lane] = 0u;
simdgroup_barrier(mem_flags::mem_threadgroup);

threadgroup atomic_uint* acnts = (threadgroup atomic_uint*)cnts;
for (uint i = lane; i < N; i += 32u) {{
  uint e = Inds[i];
  atomic_fetch_add_explicit(&acnts[e], 1u, memory_order_relaxed);
}}
simdgroup_barrier(mem_flags::mem_threadgroup);

uint c = cnts[lane];
uint off = simd_prefix_exclusive_sum(c);
offs[lane] = off;
cnts[lane] = off;
simdgroup_barrier(mem_flags::mem_threadgroup);

for (uint i = lane; i < N; i += 32u) {{
  uint e = Inds[i];
  uint pos = atomic_fetch_add_explicit(&acnts[e], 1u, memory_order_relaxed);
  TokIdx[pos]   = i >> 2;
  SlotIdx[pos]  = i;
  RWeights[pos] = float(Scores[i]);
}}
simdgroup_barrier(mem_flags::mem_threadgroup);

if (lane == 0u) {{
  uint nh = 0u, nc = 0u;
  for (uint e = 0u; e < {N_EXP}u; ++e) {{
    uint start = offs[e];
    uint tot   = cnts[e] - start;
    uint cur   = 0u;
    while (tot - cur > {HOT_THRESH}u) {{
      uint chunk = min(32u, tot - cur);
      HotMeta[nh * 3u + 0u] = e;
      HotMeta[nh * 3u + 1u] = start + cur;
      HotMeta[nh * 3u + 2u] = chunk;
      nh++;
      cur += chunk;
    }}
    if (cur < tot) {{
      ColdMeta[nc * 3u + 0u] = e;
      ColdMeta[nc * 3u + 1u] = start + cur;
      ColdMeta[nc * 3u + 2u] = tot - cur;
      nc++;
    }}
  }}
  MetaCounts[0] = nh;
  MetaCounts[1] = nc;
}}
""",
        },
        "moe_batch_gu_unified": {
            "input_names": ["X", "TokIdx", "Wgu", "Sgu", "Bgu", "HotMeta", "ColdMeta", "MetaCounts"],
            "output_names": ["MidOut"],
            "header": hdr,
            "source": f"""
const uint nh = MetaCounts[0];
const uint nc = MetaCounts[1];
const uint ty = threadgroup_position_in_grid.y;
if (ty >= nh + nc) return;

const uint tid_tg = thread_index_in_threadgroup;
const uint sg_id  = simdgroup_index_in_threadgroup;
const uint lane   = thread_index_in_simdgroup;

threadgroup half TG[{TG_HALF_ELEMS}];
threadgroup float S_tg[{GU_S_TG_ELEMS}];

if (ty < nh) {{
  if (threadgroup_position_in_grid.x >= {HOT_X_GU}u) return;
  const uint ti = ty * 3u;
  const uint e       = HotMeta[ti + 0u];
  const uint m_start = HotMeta[ti + 1u];
  const uint m_cnt   = HotMeta[ti + 2u];
  const uint col0    = threadgroup_position_in_grid.x * 32u;

  threadgroup half* Xs = TG;
  threadgroup half* Gs = TG + 1024u;
  threadgroup half* Us = TG + 2048u;
  threadgroup float* fg_tg = S_tg;
  threadgroup float* fu_tg = S_tg + 32u;

  const uint sg_r = (sg_id >> 1) * 16u;
  const uint sg_c = (sg_id & 1u) * 16u;
  const uint qid  = lane >> 2;
  const uint my_row = (qid & 4u) + ((lane >> 1) & 3u);
  const uint my_col = ((qid & 2u) << 1) + ((lane & 1u) << 1);

  simdgroup_float8x8 cg00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cg01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cg10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cg11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cu00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cu01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cu10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cu11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  auto Wguu = _goss_as_u32(Wgu);

  for (uint g = 0u; g < {NG_H}u; ++g) {{
    {{
      uint r = tid_tg >> 2;
      uint c = (tid_tg & 3u) << 3;
      if (r < m_cnt) {{
        uint tok = TokIdx[m_start + r];
        *(threadgroup uint4*)(Xs + r * 32u + c) = *_goss_as_u32x4(X + (size_t)tok * {H}u + (g << 5) + c);
      }} else {{
        *(threadgroup uint4*)(Xs + r * 32u + c) = uint4(0u);
      }}
    }}
    {{
      uint row_loc = tid_tg >> 2;
      uint w_idx   = tid_tg & 3u;
      uint n_idx   = col0 + row_loc;
      size_t gidx  = ((size_t)e * {D_FF_2}u + n_idx) * {NG_H}u + g;
      size_t uidx  = gidx + (size_t){D_FF}u * {NG_H}u;
      uint vg = Wguu[gidx * 4u + w_idx];
      uint vu = Wguu[uidx * 4u + w_idx];
      if (w_idx == 0u) {{
        fg_tg[row_loc] = e8m0_to_float(Sgu[gidx]);
        fu_tg[row_loc] = e8m0_to_float(Sgu[uidx]);
      }}
      // Stage unscaled exact E2M1 half values [-6, +6] in TG; apply E8M0 scale in float32 below.
      *(threadgroup half4*)(Gs + row_loc * 32u + w_idx * 8u)      = unpack4_e2m1(vg & 0xFFFFu);
      *(threadgroup half4*)(Gs + row_loc * 32u + w_idx * 8u + 4u) = unpack4_e2m1(vg >> 16);
      *(threadgroup half4*)(Us + row_loc * 32u + w_idx * 8u)      = unpack4_e2m1(vu & 0xFFFFu);
      *(threadgroup half4*)(Us + row_loc * 32u + w_idx * 8u + 4u) = unpack4_e2m1(vu >> 16);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {{
      simdgroup_float8x8 b00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 b01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 b10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 b11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      #pragma unroll
      for (uint k = 0u; k < 32u; k += 8u) {{
        simdgroup_half8x8 x0, x1, w0, w1;
        simdgroup_load(x0, Xs + sg_r * 32u + k, 32u);
        simdgroup_load(x1, Xs + (sg_r + 8u) * 32u + k, 32u);
        simdgroup_load(w0, Gs + (sg_c + 0u) * 32u + k, 32u, ulong2(0, 0), true);
        simdgroup_load(w1, Gs + (sg_c + 8u) * 32u + k, 32u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(b00, x0, w0, b00);
        simdgroup_multiply_accumulate(b01, x0, w1, b01);
        simdgroup_multiply_accumulate(b10, x1, w0, b10);
        simdgroup_multiply_accumulate(b11, x1, w1, b11);
      }}
      float g0a = fg_tg[sg_c + 0u + my_col], g0b = fg_tg[sg_c + 0u + my_col + 1u];
      float g1a = fg_tg[sg_c + 8u + my_col], g1b = fg_tg[sg_c + 8u + my_col + 1u];
      cg00.thread_elements()[0] += b00.thread_elements()[0] * g0a;
      cg00.thread_elements()[1] += b00.thread_elements()[1] * g0b;
      cg01.thread_elements()[0] += b01.thread_elements()[0] * g1a;
      cg01.thread_elements()[1] += b01.thread_elements()[1] * g1b;
      cg10.thread_elements()[0] += b10.thread_elements()[0] * g0a;
      cg10.thread_elements()[1] += b10.thread_elements()[1] * g0b;
      cg11.thread_elements()[0] += b11.thread_elements()[0] * g1a;
      cg11.thread_elements()[1] += b11.thread_elements()[1] * g1b;
    }}
    {{
      simdgroup_float8x8 b00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 b01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 b10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 b11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      #pragma unroll
      for (uint k = 0u; k < 32u; k += 8u) {{
        simdgroup_half8x8 x0, x1, w0, w1;
        simdgroup_load(x0, Xs + sg_r * 32u + k, 32u);
        simdgroup_load(x1, Xs + (sg_r + 8u) * 32u + k, 32u);
        simdgroup_load(w0, Us + (sg_c + 0u) * 32u + k, 32u, ulong2(0, 0), true);
        simdgroup_load(w1, Us + (sg_c + 8u) * 32u + k, 32u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(b00, x0, w0, b00);
        simdgroup_multiply_accumulate(b01, x0, w1, b01);
        simdgroup_multiply_accumulate(b10, x1, w0, b10);
        simdgroup_multiply_accumulate(b11, x1, w1, b11);
      }}
      float u0a = fu_tg[sg_c + 0u + my_col], u0b = fu_tg[sg_c + 0u + my_col + 1u];
      float u1a = fu_tg[sg_c + 8u + my_col], u1b = fu_tg[sg_c + 8u + my_col + 1u];
      cu00.thread_elements()[0] += b00.thread_elements()[0] * u0a;
      cu00.thread_elements()[1] += b00.thread_elements()[1] * u0b;
      cu01.thread_elements()[0] += b01.thread_elements()[0] * u1a;
      cu01.thread_elements()[1] += b01.thread_elements()[1] * u1b;
      cu10.thread_elements()[0] += b10.thread_elements()[0] * u0a;
      cu10.thread_elements()[1] += b10.thread_elements()[1] * u0b;
      cu11.thread_elements()[0] += b11.thread_elements()[0] * u1a;
      cu11.thread_elements()[1] += b11.thread_elements()[1] * u1b;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}

  const size_t b_base = (size_t)e * {D_FF_2}u + col0;
  const uint c0a = sg_c + my_col;
  const uint c0b = c0a + 1u;
  const uint c1a = sg_c + 8u + my_col;
  const uint c1b = c1a + 1u;
  const float bg0a = float(Bgu[b_base + c0a]), bu0a = float(Bgu[b_base + {D_FF}u + c0a]);
  const float bg0b = float(Bgu[b_base + c0b]), bu0b = float(Bgu[b_base + {D_FF}u + c0b]);
  const float bg1a = float(Bgu[b_base + c1a]), bu1a = float(Bgu[b_base + {D_FF}u + c1a]);
  const float bg1b = float(Bgu[b_base + c1b]), bu1b = float(Bgu[b_base + {D_FF}u + c1b]);
  uint r0 = sg_r + my_row;
  if (r0 < m_cnt) {{
    size_t ob = (size_t)(m_start + r0) * {D_FF}u + col0;
    {{
      float gv = min(cg00.thread_elements()[0] + bg0a, {LIMIT});
      float uv = clamp(cu00.thread_elements()[0] + bu0a, -{LIMIT}, {LIMIT});
      MidOut[ob + c0a] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));
    }}
    {{
      float gv = min(cg00.thread_elements()[1] + bg0b, {LIMIT});
      float uv = clamp(cu00.thread_elements()[1] + bu0b, -{LIMIT}, {LIMIT});
      MidOut[ob + c0b] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));
    }}
    {{
      float gv = min(cg01.thread_elements()[0] + bg1a, {LIMIT});
      float uv = clamp(cu01.thread_elements()[0] + bu1a, -{LIMIT}, {LIMIT});
      MidOut[ob + c1a] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));
    }}
    {{
      float gv = min(cg01.thread_elements()[1] + bg1b, {LIMIT});
      float uv = clamp(cu01.thread_elements()[1] + bu1b, -{LIMIT}, {LIMIT});
      MidOut[ob + c1b] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));
    }}
  }}
  uint r1 = sg_r + 8u + my_row;
  if (r1 < m_cnt) {{
    size_t ob = (size_t)(m_start + r1) * {D_FF}u + col0;
    {{
      float gv = min(cg10.thread_elements()[0] + bg0a, {LIMIT});
      float uv = clamp(cu10.thread_elements()[0] + bu0a, -{LIMIT}, {LIMIT});
      MidOut[ob + c0a] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));
    }}
    {{
      float gv = min(cg10.thread_elements()[1] + bg0b, {LIMIT});
      float uv = clamp(cu10.thread_elements()[1] + bu0b, -{LIMIT}, {LIMIT});
      MidOut[ob + c0b] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));
    }}
    {{
      float gv = min(cg11.thread_elements()[0] + bg1a, {LIMIT});
      float uv = clamp(cu11.thread_elements()[0] + bu1a, -{LIMIT}, {LIMIT});
      MidOut[ob + c1a] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));
    }}
    {{
      float gv = min(cg11.thread_elements()[1] + bg1b, {LIMIT});
      float uv = clamp(cu11.thread_elements()[1] + bu1b, -{LIMIT}, {LIMIT});
      MidOut[ob + c1b] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));
    }}
  }}
}} else {{
  const uint ti = (ty - nh) * 3u;
  const uint e       = ColdMeta[ti + 0u];
  const uint m_start = ColdMeta[ti + 1u];
  const uint m_cnt   = ColdMeta[ti + 2u];
  const uint col0    = threadgroup_position_in_grid.x * 8u + sg_id * 2u;

  threadgroup half* Xs = TG;
  const uint g_loc = lane >> 1;
  const uint h_loc = lane & 1u;
  auto Wgu4 = _goss_as_u32x4(Wgu);

  if (m_cnt <= {COLD_REG_ROWS}u) {{
{gu_reg_decls}
    for (uint g0 = 0u; g0 < {NG_H}u; g0 += 15u) {{
      uint g_cnt = min(15u, {NG_H}u - g0);
      uint k_cnt = g_cnt * 32u;
      uint k_off = g0 * 32u;
      for (uint r = 0u; r < m_cnt; ++r) {{
        uint tok = TokIdx[m_start + r];
        for (uint i = tid_tg * 8u; i < k_cnt; i += 128u * 8u) {{
          *(threadgroup uint4*)(Xs + r * 480u + i) = *_goss_as_u32x4(X + (size_t)tok * {H}u + k_off + i);
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (lane < g_cnt * 2u && col0 < {D_FF}u) {{
        uint g = g0 + g_loc;
        uint k_loc = g_loc * 32u + h_loc * 16u;
{gu_cold_body}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
{gu_cold_epilogue}
  }} else {{
    threadgroup float* cold_acc = S_tg + sg_id * {4 * HOT_THRESH}u;
    for (uint i = tid_tg; i < {GU_S_TG_ELEMS}u; i += 128u) {{
      S_tg[i] = 0.0f;
    }}
    for (uint g0 = 0u; g0 < {NG_H}u; g0 += 15u) {{
      uint g_cnt = min(15u, {NG_H}u - g0);
      uint k_cnt = g_cnt * 32u;
      uint k_off = g0 * 32u;
      for (uint r = 0u; r < m_cnt; ++r) {{
        uint tok = TokIdx[m_start + r];
        for (uint i = tid_tg * 8u; i < k_cnt; i += 128u * 8u) {{
          *(threadgroup uint4*)(Xs + r * 480u + i) = *_goss_as_u32x4(X + (size_t)tok * {H}u + k_off + i);
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const bool active = (lane < g_cnt * 2u);
      const uint g = g0 + g_loc;
      const uint k_loc = active ? (g_loc * 32u + h_loc * 16u) : 0u;
      #pragma unroll
      for (uint c = 0u; c < 2u; ++c) {{
        const uint col = col0 + c;
        if (col < {D_FF}u) {{
          float fg = 0.0f, fu = 0.0f;
          half4 wg_h0 = half4(0.0h), wg_h1 = half4(0.0h), wg_h2 = half4(0.0h), wg_h3 = half4(0.0h);
          half4 wu_h0 = half4(0.0h), wu_h1 = half4(0.0h), wu_h2 = half4(0.0h), wu_h3 = half4(0.0h);
          if (active) {{
            size_t gwi = ((size_t)e * {D_FF_2}u + col) * {NG_H}u + g;
            size_t uwi = gwi + (size_t){D_FF}u * {NG_H}u;
            uint4 wg4 = Wgu4[gwi];
            uint4 wu4 = Wgu4[uwi];
            uint2 wg2 = (h_loc == 0u) ? uint2(wg4.x, wg4.y) : uint2(wg4.z, wg4.w);
            uint2 wu2 = (h_loc == 0u) ? uint2(wu4.x, wu4.y) : uint2(wu4.z, wu4.w);
            fg = e8m0_to_float(Sgu[gwi]);
            fu = e8m0_to_float(Sgu[uwi]);
            wg_h0 = unpack4_e2m1(wg2.x & 0xFFFFu);
            wg_h1 = unpack4_e2m1(wg2.x >> 16);
            wg_h2 = unpack4_e2m1(wg2.y & 0xFFFFu);
            wg_h3 = unpack4_e2m1(wg2.y >> 16);
            wu_h0 = unpack4_e2m1(wu2.x & 0xFFFFu);
            wu_h1 = unpack4_e2m1(wu2.x >> 16);
            wu_h2 = unpack4_e2m1(wu2.y & 0xFFFFu);
            wu_h3 = unpack4_e2m1(wu2.y >> 16);
          }}
          for (uint r = 0u; r < m_cnt; ++r) {{
            float dg = 0.0f, du = 0.0f;
            if (active) {{
              const threadgroup half4* xp = (const threadgroup half4*)(Xs + r * 480u + k_loc);
              float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
              dg = (dot(x0, float4(wg_h0)) + dot(x1, float4(wg_h1)) + dot(x2, float4(wg_h2)) + dot(x3, float4(wg_h3))) * fg;
              du = (dot(x0, float4(wu_h0)) + dot(x1, float4(wu_h1)) + dot(x2, float4(wu_h2)) + dot(x3, float4(wu_h3))) * fu;
            }}
            float gs = simd_sum(dg);
            float us = simd_sum(du);
            if (lane == 0u) {{
              cold_acc[c * {2 * HOT_THRESH}u + r * 2u + 0u] += gs;
              cold_acc[c * {2 * HOT_THRESH}u + r * 2u + 1u] += us;
            }}
          }}
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lane < m_cnt) {{
      #pragma unroll
      for (uint c = 0u; c < 2u; ++c) {{
        const uint col = col0 + c;
        if (col < {D_FF}u) {{
          float bgv = float(Bgu[(size_t)e * {D_FF_2}u + col]);
          float buv = float(Bgu[(size_t)e * {D_FF_2}u + {D_FF}u + col]);
          float gs = cold_acc[c * {2 * HOT_THRESH}u + lane * 2u + 0u];
          float us = cold_acc[c * {2 * HOT_THRESH}u + lane * 2u + 1u];
          float gv = min(gs + bgv, {LIMIT});
          float uv = clamp(us + buv, -{LIMIT}, {LIMIT});
          MidOut[(size_t)(m_start + lane) * {D_FF}u + col] = half((uv + 1.0f) * (gv / (1.0f + exp(-gv * {ALPHA}))));
        }}
      }}
    }}
  }}
}}
""",
        },
        "moe_batch_dn_unified": {
            "input_names": ["MidOut", "SlotIdx", "RWeights", "Wd", "Sd", "Bd", "HotMeta", "ColdMeta", "MetaCounts"],
            "output_names": ["YSlots"],
            "header": hdr,
            "source": f"""
const uint nh = MetaCounts[0];
const uint nc = MetaCounts[1];
const uint ty = threadgroup_position_in_grid.y;
if (ty >= nh + nc) return;

const uint tid_tg = thread_index_in_threadgroup;
const uint sg_id  = simdgroup_index_in_threadgroup;
const uint lane   = thread_index_in_simdgroup;

threadgroup half TG[{TG_HALF_ELEMS}];
threadgroup float S_tg[{DN_S_TG_ELEMS}];

if (ty < nh) {{
  if (threadgroup_position_in_grid.x >= {HOT_X_DN}u) return;
  const uint ti = ty * 3u;
  const uint e       = HotMeta[ti + 0u];
  const uint m_start = HotMeta[ti + 1u];
  const uint m_cnt   = HotMeta[ti + 2u];
  const uint col0    = threadgroup_position_in_grid.x * 64u;

  threadgroup half* Xs = TG;
  threadgroup half* Ws = TG + 1024u;
  threadgroup float* fd_tg = S_tg;

  const uint sg_r = (sg_id >> 1) * 16u;
  const uint sg_c = (sg_id & 1u) * 32u;
  const uint qid  = lane >> 2;
  const uint my_row = (qid & 4u) + ((lane >> 1) & 3u);
  const uint my_col = ((qid & 2u) << 1) + ((lane & 1u) << 1);

  simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  auto Wdu = _goss_as_u32(Wd);

  for (uint g = 0u; g < {NG_D}u; ++g) {{
    {{
      uint r = tid_tg >> 2;
      uint c = (tid_tg & 3u) << 3;
      if (r < m_cnt) *(threadgroup uint4*)(Xs + r * 32u + c) = *_goss_as_u32x4(MidOut + (size_t)(m_start + r) * {D_FF}u + (g << 5) + c);
      else *(threadgroup uint4*)(Xs + r * 32u + c) = uint4(0u);
    }}
    #pragma unroll
    for (uint rep = 0; rep < 2u; ++rep) {{
      uint idx     = tid_tg + rep * 128u;
      uint row_loc = idx >> 2;
      uint w_idx   = idx & 3u;
      uint n_idx   = col0 + row_loc;
      size_t gidx  = ((size_t)e * {H}u + n_idx) * {NG_D}u + g;
      uint vd = Wdu[gidx * 4u + w_idx];
      if (w_idx == 0u) {{
        fd_tg[row_loc] = e8m0_to_float(Sd[gidx]);
      }}
      // Stage unscaled exact E2M1 half values [-6, +6] in TG; apply E8M0 scale in float32 below.
      *(threadgroup half4*)(Ws + row_loc * 32u + w_idx * 8u)      = unpack4_e2m1(vd & 0xFFFFu);
      *(threadgroup half4*)(Ws + row_loc * 32u + w_idx * 8u + 4u) = unpack4_e2m1(vd >> 16);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 b00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 b13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint k = 0u; k < 32u; k += 8u) {{
      simdgroup_half8x8 x0, x1, w0, w1, w2, w3;
      simdgroup_load(x0, Xs + sg_r * 32u + k, 32u);
      simdgroup_load(x1, Xs + (sg_r + 8u) * 32u + k, 32u);
      simdgroup_load(w0, Ws + (sg_c + 0u) * 32u + k, 32u, ulong2(0, 0), true);
      simdgroup_load(w1, Ws + (sg_c + 8u) * 32u + k, 32u, ulong2(0, 0), true);
      simdgroup_load(w2, Ws + (sg_c + 16u) * 32u + k, 32u, ulong2(0, 0), true);
      simdgroup_load(w3, Ws + (sg_c + 24u) * 32u + k, 32u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(b00, x0, w0, b00);
      simdgroup_multiply_accumulate(b01, x0, w1, b01);
      simdgroup_multiply_accumulate(b02, x0, w2, b02);
      simdgroup_multiply_accumulate(b03, x0, w3, b03);
      simdgroup_multiply_accumulate(b10, x1, w0, b10);
      simdgroup_multiply_accumulate(b11, x1, w1, b11);
      simdgroup_multiply_accumulate(b12, x1, w2, b12);
      simdgroup_multiply_accumulate(b13, x1, w3, b13);
    }}
    float s0a = fd_tg[sg_c + 0u + my_col],  s0b = fd_tg[sg_c + 0u + my_col + 1u];
    float s1a = fd_tg[sg_c + 8u + my_col],  s1b = fd_tg[sg_c + 8u + my_col + 1u];
    float s2a = fd_tg[sg_c + 16u + my_col], s2b = fd_tg[sg_c + 16u + my_col + 1u];
    float s3a = fd_tg[sg_c + 24u + my_col], s3b = fd_tg[sg_c + 24u + my_col + 1u];
    c00.thread_elements()[0] += b00.thread_elements()[0] * s0a; c00.thread_elements()[1] += b00.thread_elements()[1] * s0b;
    c01.thread_elements()[0] += b01.thread_elements()[0] * s1a; c01.thread_elements()[1] += b01.thread_elements()[1] * s1b;
    c02.thread_elements()[0] += b02.thread_elements()[0] * s2a; c02.thread_elements()[1] += b02.thread_elements()[1] * s2b;
    c03.thread_elements()[0] += b03.thread_elements()[0] * s3a; c03.thread_elements()[1] += b03.thread_elements()[1] * s3b;
    c10.thread_elements()[0] += b10.thread_elements()[0] * s0a; c10.thread_elements()[1] += b10.thread_elements()[1] * s0b;
    c11.thread_elements()[0] += b11.thread_elements()[0] * s1a; c11.thread_elements()[1] += b11.thread_elements()[1] * s1b;
    c12.thread_elements()[0] += b12.thread_elements()[0] * s2a; c12.thread_elements()[1] += b12.thread_elements()[1] * s2b;
    c13.thread_elements()[0] += b13.thread_elements()[0] * s3a; c13.thread_elements()[1] += b13.thread_elements()[1] * s3b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}

  const size_t b_base = (size_t)e * {H}u + col0 + sg_c + my_col;
  const float bd0a = float(Bd[b_base + 0u]),  bd0b = float(Bd[b_base + 1u]);
  const float bd1a = float(Bd[b_base + 8u]),  bd1b = float(Bd[b_base + 9u]);
  const float bd2a = float(Bd[b_base + 16u]), bd2b = float(Bd[b_base + 17u]);
  const float bd3a = float(Bd[b_base + 24u]), bd3b = float(Bd[b_base + 25u]);
  uint r0 = sg_r + my_row;
  if (r0 < m_cnt) {{
    float rw = float(RWeights[m_start + r0]);
    uint slot = SlotIdx[m_start + r0];
    size_t ybase = (size_t)slot * {H}u + col0 + sg_c + my_col;
    YSlots[ybase + 0u]  = (c00.thread_elements()[0] + bd0a) * rw;
    YSlots[ybase + 1u]  = (c00.thread_elements()[1] + bd0b) * rw;
    YSlots[ybase + 8u]  = (c01.thread_elements()[0] + bd1a) * rw;
    YSlots[ybase + 9u]  = (c01.thread_elements()[1] + bd1b) * rw;
    YSlots[ybase + 16u] = (c02.thread_elements()[0] + bd2a) * rw;
    YSlots[ybase + 17u] = (c02.thread_elements()[1] + bd2b) * rw;
    YSlots[ybase + 24u] = (c03.thread_elements()[0] + bd3a) * rw;
    YSlots[ybase + 25u] = (c03.thread_elements()[1] + bd3b) * rw;
  }}
  uint r1 = sg_r + 8u + my_row;
  if (r1 < m_cnt) {{
    float rw = float(RWeights[m_start + r1]);
    uint slot = SlotIdx[m_start + r1];
    size_t ybase = (size_t)slot * {H}u + col0 + sg_c + my_col;
    YSlots[ybase + 0u]  = (c10.thread_elements()[0] + bd0a) * rw;
    YSlots[ybase + 1u]  = (c10.thread_elements()[1] + bd0b) * rw;
    YSlots[ybase + 8u]  = (c11.thread_elements()[0] + bd1a) * rw;
    YSlots[ybase + 9u]  = (c11.thread_elements()[1] + bd1b) * rw;
    YSlots[ybase + 16u] = (c12.thread_elements()[0] + bd2a) * rw;
    YSlots[ybase + 17u] = (c12.thread_elements()[1] + bd2b) * rw;
    YSlots[ybase + 24u] = (c13.thread_elements()[0] + bd3a) * rw;
    YSlots[ybase + 25u] = (c13.thread_elements()[1] + bd3b) * rw;
  }}
}} else {{
  const uint ti = (ty - nh) * 3u;
  const uint e       = ColdMeta[ti + 0u];
  const uint m_start = ColdMeta[ti + 1u];
  const uint m_cnt   = ColdMeta[ti + 2u];
  const uint col0    = threadgroup_position_in_grid.x * 16u + sg_id * 4u;

  threadgroup half* Xs = TG;
  const uint g_loc = lane >> 1;
  const uint h_loc = lane & 1u;
  auto Wd4 = _goss_as_u32x4(Wd);

  if (m_cnt <= {COLD_REG_ROWS}u) {{
{dn_reg_decls}
    for (uint g0 = 0u; g0 < {NG_D}u; g0 += 15u) {{
      uint g_cnt = min(15u, {NG_D}u - g0);
      uint k_cnt = g_cnt * 32u;
      uint k_off = g0 * 32u;
      for (uint r = 0u; r < m_cnt; ++r) {{
        for (uint i = tid_tg * 8u; i < k_cnt; i += 128u * 8u) {{
          *(threadgroup uint4*)(Xs + r * 480u + i) = *_goss_as_u32x4(MidOut + (size_t)(m_start + r) * {D_FF}u + k_off + i);
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (lane < g_cnt * 2u && col0 < {H}u) {{
        uint g = g0 + g_loc;
        uint k_loc = g_loc * 32u + h_loc * 16u;
{dn_cold_body}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
{dn_cold_epilogue}
  }} else {{
    threadgroup float* cold_acc = S_tg + sg_id * {4 * HOT_THRESH}u;
    for (uint i = tid_tg; i < {DN_S_TG_ELEMS}u; i += 128u) {{
      S_tg[i] = 0.0f;
    }}
    for (uint g0 = 0u; g0 < {NG_D}u; g0 += 15u) {{
      uint g_cnt = min(15u, {NG_D}u - g0);
      uint k_cnt = g_cnt * 32u;
      uint k_off = g0 * 32u;
      for (uint r = 0u; r < m_cnt; ++r) {{
        for (uint i = tid_tg * 8u; i < k_cnt; i += 128u * 8u) {{
          *(threadgroup uint4*)(Xs + r * 480u + i) = *_goss_as_u32x4(MidOut + (size_t)(m_start + r) * {D_FF}u + k_off + i);
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const bool active = (lane < g_cnt * 2u);
      const uint g = g0 + g_loc;
      const uint k_loc = active ? (g_loc * 32u + h_loc * 16u) : 0u;
      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) {{
        const uint col = col0 + c;
        if (col < {H}u) {{
          float fd = 0.0f;
          half4 wd_h0 = half4(0.0h), wd_h1 = half4(0.0h), wd_h2 = half4(0.0h), wd_h3 = half4(0.0h);
          if (active) {{
            size_t wi = ((size_t)e * {H}u + col) * {NG_D}u + g;
            uint4 wd4 = Wd4[wi];
            uint2 wd2 = (h_loc == 0u) ? uint2(wd4.x, wd4.y) : uint2(wd4.z, wd4.w);
            fd = e8m0_to_float(Sd[wi]);
            wd_h0 = unpack4_e2m1(wd2.x & 0xFFFFu);
            wd_h1 = unpack4_e2m1(wd2.x >> 16);
            wd_h2 = unpack4_e2m1(wd2.y & 0xFFFFu);
            wd_h3 = unpack4_e2m1(wd2.y >> 16);
          }}
          for (uint r = 0u; r < m_cnt; ++r) {{
            float dd = 0.0f;
            if (active) {{
              const threadgroup half4* xp = (const threadgroup half4*)(Xs + r * 480u + k_loc);
              float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
              dd = (dot(x0, float4(wd_h0)) + dot(x1, float4(wd_h1)) + dot(x2, float4(wd_h2)) + dot(x3, float4(wd_h3))) * fd;
            }}
            float ds = simd_sum(dd);
            if (lane == 0u) {{
              cold_acc[c * {HOT_THRESH}u + r] += ds;
            }}
          }}
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lane < m_cnt) {{
      const float rw = float(RWeights[m_start + lane]);
      const uint slot = SlotIdx[m_start + lane];
      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) {{
        const uint col = col0 + c;
        if (col < {H}u) {{
          float bdv = float(Bd[(size_t)e * {H}u + col]);
          float ds = cold_acc[c * {HOT_THRESH}u + lane];
          YSlots[(size_t)slot * {H}u + col] = (ds + bdv) * rw;
        }}
      }}
    }}
  }}
}}
""",
        },
        "moe_reduce4_resid_bf16": {
            "input_names": ["YSlots", "H"],
            "output_names": ["HOut"],
            "header": hdr,
            "source": f"""
uint col4 = thread_position_in_grid.x;
uint b = thread_position_in_grid.y;
if (col4 >= {H // 4}u) return;
const device float4* Y4 = (const device float4*)YSlots;
size_t s0 = ((size_t)b * 4u) * {H // 4}u + col4;
float4 acc = Y4[s0] + Y4[s0 + {H // 4}u] + Y4[s0 + {2 * (H // 4)}u] + Y4[s0 + {3 * (H // 4)}u];
size_t hb = (size_t)b * {H}u + col4 * 4u;
HOut[hb + 0u] = bfloat16_t(float(H[hb + 0u]) + acc.x);
HOut[hb + 1u] = bfloat16_t(float(H[hb + 1u]) + acc.y);
HOut[hb + 2u] = bfloat16_t(float(H[hb + 2u]) + acc.z);
HOut[hb + 3u] = bfloat16_t(float(H[hb + 3u]) + acc.w);
""",
        },
    }
    if include_apple10_nax:
        sources.update(render_apple10_nax_kernel_sources(spec))
    return sources


# ---------------------------------------------------------------------------
# Apple10 (M5+ NAX) Exact-bfloat BK=64 MXFP4 NAXTile MoE & Hydragen P1 Kernels
# ---------------------------------------------------------------------------

NAX_BK: int = 64
NAX_BK_PAD: int = 72
MOE_NAX_MIN_TOKENS: int = 24
MOE_NAX_BM64_MIN_TOKENS: int = 192


def max_nax_tiles(n_assign: int, num_experts: int, bm: int) -> int:
    """Provably tight upper bound on fixed-`BM` tiles across `num_experts` experts."""
    if n_assign <= 0:
        return 1
    return max(1, min(int(n_assign), int(num_experts) + (int(n_assign) // int(bm))))


_APPLE10_NAX_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define MX_NAX_UNROLL _Pragma("clang loop unroll(full)")
#define MX_NAX_NO_UNROLL _Pragma("clang loop unroll(disable)")

constant float kE2M1_F32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Bit-exact IEEE-754 bfloat16 bit-patterns for s=0 (2^-127) and s=1 (2^-126),
// stored via raw ushort4 so Apple10 Metal fast-math FTZ cannot flush subnormals.
constant ushort kE2M1_BF16_S0[16] = {
    0x0000u, 0x0020u, 0x0040u, 0x0060u, 0x0080u, 0x00c0u, 0x0100u, 0x0140u,
    0x8000u, 0x8020u, 0x8040u, 0x8060u, 0x8080u, 0x80c0u, 0x8100u, 0x8140u
};
constant ushort kE2M1_BF16_S1[16] = {
    0x0000u, 0x0040u, 0x0080u, 0x00c0u, 0x0100u, 0x0140u, 0x0180u, 0x01c0u,
    0x8000u, 0x8040u, 0x8080u, 0x80c0u, 0x8100u, 0x8140u, 0x8180u, 0x81c0u
};

// Decode 32 MXFP4 weights (uint4 + uchar E8M0 scale) into threadgroup bfloat[32] at 0.0 ULP across s in [0..253].
inline void mxfp4_decode_32_bf16_tg(uint4 w4, uchar s, threadgroup bfloat* dst) {
    if (s >= 2u) {
        threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst);
        float sc = as_type<float>(uint(s) << 23);
        d4[0] = bfloat4(float4(kE2M1_F32[w4.x & 15u], kE2M1_F32[(w4.x >> 4) & 15u], kE2M1_F32[(w4.x >> 8) & 15u], kE2M1_F32[(w4.x >> 12) & 15u]) * sc);
        d4[1] = bfloat4(float4(kE2M1_F32[(w4.x >> 16) & 15u], kE2M1_F32[(w4.x >> 20) & 15u], kE2M1_F32[(w4.x >> 24) & 15u], kE2M1_F32[(w4.x >> 28) & 15u]) * sc);
        d4[2] = bfloat4(float4(kE2M1_F32[w4.y & 15u], kE2M1_F32[(w4.y >> 4) & 15u], kE2M1_F32[(w4.y >> 8) & 15u], kE2M1_F32[(w4.y >> 12) & 15u]) * sc);
        d4[3] = bfloat4(float4(kE2M1_F32[(w4.y >> 16) & 15u], kE2M1_F32[(w4.y >> 20) & 15u], kE2M1_F32[(w4.y >> 24) & 15u], kE2M1_F32[(w4.y >> 28) & 15u]) * sc);
        d4[4] = bfloat4(float4(kE2M1_F32[w4.z & 15u], kE2M1_F32[(w4.z >> 4) & 15u], kE2M1_F32[(w4.z >> 8) & 15u], kE2M1_F32[(w4.z >> 12) & 15u]) * sc);
        d4[5] = bfloat4(float4(kE2M1_F32[(w4.z >> 16) & 15u], kE2M1_F32[(w4.z >> 20) & 15u], kE2M1_F32[(w4.z >> 24) & 15u], kE2M1_F32[(w4.z >> 28) & 15u]) * sc);
        d4[6] = bfloat4(float4(kE2M1_F32[w4.w & 15u], kE2M1_F32[(w4.w >> 4) & 15u], kE2M1_F32[(w4.w >> 8) & 15u], kE2M1_F32[(w4.w >> 12) & 15u]) * sc);
        d4[7] = bfloat4(float4(kE2M1_F32[(w4.w >> 16) & 15u], kE2M1_F32[(w4.w >> 20) & 15u], kE2M1_F32[(w4.w >> 24) & 15u], kE2M1_F32[(w4.w >> 28) & 15u]) * sc);
    } else {
        constant ushort* tab = (s == 0u) ? kE2M1_BF16_S0 : kE2M1_BF16_S1;
        threadgroup ushort4* d4_u = reinterpret_cast<threadgroup ushort4*>(dst);
        uint words[4] = { w4.x, w4.y, w4.z, w4.w };
        MX_NAX_UNROLL
        for (uint wi = 0u; wi < 4u; ++wi) {
            uint w = words[wi];
            d4_u[wi * 2u + 0u] = ushort4(
                tab[(w      ) & 15u],
                tab[(w >>  4) & 15u],
                tab[(w >>  8) & 15u],
                tab[(w >> 12) & 15u]
            );
            d4_u[wi * 2u + 1u] = ushort4(
                tab[(w >> 16) & 15u],
                tab[(w >> 20) & 15u],
                tab[(w >> 24) & 15u],
                tab[(w >> 28) & 15u]
            );
        }
    }
}

inline uint4 mx_nax_load_mxfp4_block(const device uint* p, size_t gidx) {
    return *reinterpret_cast<const device uint4*>(p + gidx * 4u);
}
inline uint4 mx_nax_load_mxfp4_block(const constant uint* p, size_t gidx) {
    const constant uint* q = p + gidx * 4u;
    return uint4(q[0], q[1], q[2], q[3]);
}
inline uint4 mx_nax_load_mxfp4_block(const device uchar* p, size_t gidx) {
    return *reinterpret_cast<const device uint4*>(p + gidx * 16u);
}
inline uint4 mx_nax_load_mxfp4_block(const constant uchar* p, size_t gidx) {
    const constant uint* q = reinterpret_cast<const constant uint*>(p + gidx * 16u);
    return uint4(q[0], q[1], q[2], q[3]);
}

inline short2 mx_nax_get_coord(ushort simd_lid) {
    const short qid = short(simd_lid >> 2);
    const short fm = ((qid & 4) | (short(simd_lid >> 1) & 3));
    const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
    return short2(fn, fm);
}

template <typename OpT>
inline metal::vec<OpT, 4> mx_nax_load4(const device OpT* p) {
    return *reinterpret_cast<const device metal::vec<OpT, 4>*>(p);
}
template <typename OpT>
inline metal::vec<OpT, 4> mx_nax_load4(const constant OpT* p) {
    return metal::vec<OpT, 4>(p[0], p[1], p[2], p[3]);
}

template <typename OpT, typename InPtr>
inline void mx_nax_frag_load_dev_aligned(
    thread metal::vec<OpT, 8>& dst,
    InPtr src,
    int ld,
    short2 sc,
    short off_r,
    short off_c
) {
    const int c = int(sc.x + off_c);
    const int r0 = int(sc.y + off_r);
    const int r1 = r0 + 8;
    const metal::vec<OpT, 4> v0 = mx_nax_load4<OpT>(src + (size_t)r0 * ld + c);
    const metal::vec<OpT, 4> v1 = mx_nax_load4<OpT>(src + (size_t)r1 * ld + c);
    dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

template <typename OpT, typename InPtr>
inline void mx_nax_frag_load_dev_rows(
    thread metal::vec<OpT, 8>& dst,
    InPtr src,
    int ld,
    short2 sc,
    short off_r,
    short off_c,
    short lim_r
) {
    const int c = int(sc.x + off_c);
    const short r0 = sc.y + off_r;
    const short r1 = r0 + 8;
    if (r0 < lim_r) {
        const metal::vec<OpT, 4> v0 = mx_nax_load4<OpT>(src + (size_t)r0 * ld + c);
        dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    } else {
        dst[0] = OpT(0); dst[1] = OpT(0); dst[2] = OpT(0); dst[3] = OpT(0);
    }
    if (r1 < lim_r) {
        const metal::vec<OpT, 4> v1 = mx_nax_load4<OpT>(src + (size_t)r1 * ld + c);
        dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
    } else {
        dst[4] = OpT(0); dst[5] = OpT(0); dst[6] = OpT(0); dst[7] = OpT(0);
    }
}

template <typename OpT, typename InPtr>
inline void mx_nax_frag_load_dev_gathered(
    thread metal::vec<OpT, 8>& dst,
    InPtr src_base,
    int ld,
    const threadgroup uint* toks_sg,
    short2 sc,
    short off_r,
    short off_c,
    short lim_r
) {
    const int c = int(sc.x + off_c);
    const short r0 = sc.y + off_r;
    const short r1 = r0 + 8;
    if (r0 < lim_r) {
        const size_t tok0 = size_t(toks_sg[r0]);
        const metal::vec<OpT, 4> v0 = mx_nax_load4<OpT>(src_base + tok0 * ld + c);
        dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    } else {
        dst[0] = OpT(0); dst[1] = OpT(0); dst[2] = OpT(0); dst[3] = OpT(0);
    }
    if (r1 < lim_r) {
        const size_t tok1 = size_t(toks_sg[r1]);
        const metal::vec<OpT, 4> v1 = mx_nax_load4<OpT>(src_base + tok1 * ld + c);
        dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
    } else {
        dst[4] = OpT(0); dst[5] = OpT(0); dst[6] = OpT(0); dst[7] = OpT(0);
    }
}

template <typename OpT, int LD>
inline void mx_nax_frag_load_tg(
    thread metal::vec<OpT, 8>& dst,
    const threadgroup OpT* src,
    short2 sc,
    short off_r,
    short off_c
) {
    const int c = int(sc.x + off_c);
    const int r0 = int(sc.y + off_r);
    const int r1 = r0 + 8;
    const metal::vec<OpT, 4> v0 = *reinterpret_cast<const threadgroup metal::vec<OpT, 4>*>(src + r0 * LD + c);
    const metal::vec<OpT, 4> v1 = *reinterpret_cast<const threadgroup metal::vec<OpT, 4>*>(src + r1 * LD + c);
    dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

template <typename AType, typename BType, bool RELAXED = true>
inline void mx_nax_mma_16x32x16(
    thread metal::vec<float, 8>& Cn0,
    thread metal::vec<float, 8>& Cn1,
    const thread metal::vec<AType, 8>& A,
    const thread metal::vec<BType, 8>& Bn0,
    const thread metal::vec<BType, 8>& Bn1
) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, RELAXED,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<AType, BType, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<AType, BType, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    MX_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {
        ct_a[i] = A[i];
    }
    MX_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {
        ct_b[i] = Bn0[i];
        ct_b[8 + i] = Bn1[i];
    }
    MX_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {
        ct_c[i] = Cn0[i];
        ct_c[8 + i] = Cn1[i];
    }
    gemm_op.run(ct_a, ct_b, ct_c);
    MX_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {
        Cn0[i] = ct_c[i];
        Cn1[i] = ct_c[8 + i];
    }
}
"""


def build_apple10_nax_header() -> str:
    """Return the Apple10 Metal 4 NAXTile + 0.0 ULP exact-`bfloat` MXFP4 header."""
    return _APPLE10_NAX_HEADER


def _render_moe_build_nax_tiles_source(num_experts: int) -> str:
    return f"""
    uint lane = thread_index_in_simdgroup;
    uint M = Params[0];
    uint BM = Params[1];
    uint N = M * 4u;

    threadgroup uint cnts[32];
    threadgroup uint offs[32];
    cnts[lane] = 0u;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup atomic_uint* acnts = (threadgroup atomic_uint*)cnts;
    for (uint i = lane; i < N; i += 32u) {{
        uint e = Inds[i];
        atomic_fetch_add_explicit(&acnts[e], 1u, memory_order_relaxed);
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint c = cnts[lane];
    uint off = simd_prefix_exclusive_sum(c);
    offs[lane] = off;
    cnts[lane] = off;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < N; i += 32u) {{
        uint e = Inds[i];
        uint pos = atomic_fetch_add_explicit(&acnts[e], 1u, memory_order_relaxed);
        TokIdx[pos]   = i >> 2;
        SlotIdx[pos]  = i;
        RWeights[pos] = float(Scores[i]);
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {{
        uint nt = 0u;
        for (uint e = 0u; e < {num_experts}u; ++e) {{
            uint start = offs[e];
            uint tot   = cnts[e] - start;
            for (uint cur = 0u; cur < tot; cur += BM) {{
                uint chunk = min(BM, tot - cur);
                TileMeta[nt * 3u + 0u] = e;
                TileMeta[nt * 3u + 1u] = start + cur;
                TileMeta[nt * 3u + 2u] = chunk;
                nt++;
            }}
        }}
        TileCount[0] = nt;
    }}
"""


def _render_moe_gu_swiglu_naxtile_source(
    spec: KernelSpec,
    *,
    bm: int,
    bn_eff: int,
    wm: int,
    relaxed: bool = True,
) -> str:
    """Render zero-`tg_x` exact-`bfloat` `BK=64` fused Gate+Up+Bias+SwiGLU `NAXTile` kernel (`<= 9.0 KiB` `Ws`)."""
    h_dim = spec.hidden_size
    d_ff = spec.intermediate_size
    ws_rows = 2 * bn_eff
    ws_bytes = ws_rows * NAX_BK_PAD * 2
    if ws_bytes > 9216:
        raise ValueError(f"Ws bytes {ws_bytes} exceeds 9.0 KiB (9216 B)")
    threads = wm * 32
    if threads != ws_rows * 2:
        raise ValueError(f"Expected 2 threads/row (threads={threads}, ws_rows={ws_rows})")

    sm = bm // wm
    tm = sm // 16
    tn_half = bn_eff // 16
    ng_h = h_dim // 32
    nk64 = h_dim // 64
    d_ff_2 = 2 * d_ff
    rel_str = "true" if relaxed else "false"
    lim_s = f"{float(spec.swiglu_limit):.6f}f"
    alp_s = f"{float(spec.swiglu_alpha):.6f}f"

    d_decls_lines: list[str] = []
    for mm in range(tm):
        for nn in range(tn_half):
            d_decls_lines.append(f"    metal::vec<float, 8> g_{mm}_{nn} = metal::vec<float, 8>(0.0f);")
            d_decls_lines.append(f"    metal::vec<float, 8> u_{mm}_{nn} = metal::vec<float, 8>(0.0f);")
    d_decls = "\n".join(d_decls_lines)

    use_kk1_loop = (tm * tn_half * 2) >= 4
    mma_lines: list[str] = []
    if use_kk1_loop:
        mma_lines.append("            MX_NAX_NO_UNROLL")
        mma_lines.append("            for (int kk1 = 0; kk1 < 64; kk1 += 32) {")
        for mm in range(tm):
            for kk in range(2):
                mma_lines.append(f"                metal::vec<bfloat, 8> a_{mm}_{kk};")
                mma_lines.append(
                    f"                mx_nax_frag_load_dev_gathered<bfloat>("
                    f"a_{mm}_{kk}, X + (size_t)(k_off + uint(kk1)), {h_dim}, tg_toks + tm, "
                    f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                )
        for kk in range(2):
            mma_lines.append(f"                metal::vec<bfloat, 8> bg0_{kk}, bg1_{kk}, bu0_{kk}, bu1_{kk};")
            mma_lines.append(f"                mx_nax_frag_load_tg<bfloat, {NAX_BK_PAD}>(bg0_{kk}, Ws + kk1, sc_coord, short(0), short({kk * 16}));")
            mma_lines.append(f"                mx_nax_frag_load_tg<bfloat, {NAX_BK_PAD}>(bg1_{kk}, Ws + kk1, sc_coord, short(16), short({kk * 16}));")
            mma_lines.append(f"                mx_nax_frag_load_tg<bfloat, {NAX_BK_PAD}>(bu0_{kk}, Ws + {32 * NAX_BK_PAD} + kk1, sc_coord, short(0), short({kk * 16}));")
            mma_lines.append(f"                mx_nax_frag_load_tg<bfloat, {NAX_BK_PAD}>(bu1_{kk}, Ws + {32 * NAX_BK_PAD} + kk1, sc_coord, short(16), short({kk * 16}));")
        for mm in range(tm):
            for kk in range(2):
                mma_lines.append(f"                mx_nax_mma_16x32x16<bfloat, bfloat, {rel_str}>(g_{mm}_0, g_{mm}_1, a_{mm}_{kk}, bg0_{kk}, bg1_{kk});")
                mma_lines.append(f"                mx_nax_mma_16x32x16<bfloat, bfloat, {rel_str}>(u_{mm}_0, u_{mm}_1, a_{mm}_{kk}, bu0_{kk}, bu1_{kk});")
        mma_lines.append("            }")
    else:
        for ks in (0, 32):
            mma_lines.append("            {")
            for mm in range(tm):
                for kk in range(2):
                    mma_lines.append(f"                metal::vec<bfloat, 8> a_{mm}_{kk};")
                    mma_lines.append(
                        f"                mx_nax_frag_load_dev_gathered<bfloat>("
                        f"a_{mm}_{kk}, X + (size_t)(k_off + {ks}u), {h_dim}, tg_toks + tm, "
                        f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                    )
            for kk in range(2):
                mma_lines.append(f"                metal::vec<bfloat, 8> bg_{kk}, bu_{kk};")
                mma_lines.append(f"                mx_nax_frag_load_tg<bfloat, {NAX_BK_PAD}>(bg_{kk}, Ws + {ks}, sc_coord, short(0), short({kk * 16}));")
                mma_lines.append(f"                mx_nax_frag_load_tg<bfloat, {NAX_BK_PAD}>(bu_{kk}, Ws + {16 * NAX_BK_PAD + ks}, sc_coord, short(0), short({kk * 16}));")
            for mm in range(tm):
                for kk in range(2):
                    mma_lines.append(f"                mx_nax_mma_16x32x16<bfloat, bfloat, {rel_str}>(g_{mm}_0, u_{mm}_0, a_{mm}_{kk}, bg_{kk}, bu_{kk});")
            mma_lines.append("            }")
    mma_body = "\n".join(mma_lines)

    epi_lines: list[str] = []
    for nn in range(tn_half):
        epi_lines.append("        {")
        epi_lines.append(f"            const uint c0 = col0 + uint(sc_coord.x) + {nn * 16}u;")
        epi_lines.append("            float bg_v[4], bu_v[4];")
        epi_lines.append("            MX_NAX_UNROLL")
        epi_lines.append("            for (uint j = 0u; j < 4u; ++j) {")
        epi_lines.append("                uint col = c0 + j;")
        epi_lines.append(f"                if (col < {d_ff}u) {{")
        epi_lines.append("                    bg_v[j] = float(Bgu[b_base + col]);")
        epi_lines.append(f"                    bu_v[j] = float(Bgu[b_base + {d_ff}u + col]);")
        epi_lines.append("                } else {")
        epi_lines.append("                    bg_v[j] = 0.0f; bu_v[j] = 0.0f;")
        epi_lines.append("                }")
        epi_lines.append("            }")
        for mm in range(tm):
            epi_lines.append("            {")
            epi_lines.append(f"                const short r0 = sc_coord.y + short({mm * 16});")
            epi_lines.append("                const short r1 = r0 + 8;")
            epi_lines.append("                if (r0 < sgp_sm) {")
            epi_lines.append(f"                    device bfloat* op0 = MidOut + (size_t)(m_start + uint(tm + r0)) * {d_ff}u + c0;")
            epi_lines.append("                    MX_NAX_UNROLL")
            epi_lines.append("                    for (uint j = 0u; j < 4u; ++j) {")
            epi_lines.append(f"                        if (c0 + j < {d_ff}u) {{")
            epi_lines.append(f"                            float gv = min(g_{mm}_{nn}[j] + bg_v[j], {lim_s});")
            epi_lines.append(f"                            float uv = clamp(u_{mm}_{nn}[j] + bu_v[j], -{lim_s}, {lim_s});")
            epi_lines.append(f"                            op0[j] = bfloat((uv + 1.0f) * (gv / (1.0f + metal::exp(-gv * {alp_s}))));")
            epi_lines.append("                        }")
            epi_lines.append("                    }")
            epi_lines.append("                }")
            epi_lines.append("                if (r1 < sgp_sm) {")
            epi_lines.append(f"                    device bfloat* op1 = MidOut + (size_t)(m_start + uint(tm + r1)) * {d_ff}u + c0;")
            epi_lines.append("                    MX_NAX_UNROLL")
            epi_lines.append("                    for (uint j = 0u; j < 4u; ++j) {")
            epi_lines.append(f"                        if (c0 + j < {d_ff}u) {{")
            epi_lines.append(f"                            float gv = min(g_{mm}_{nn}[4u + j] + bg_v[j], {lim_s});")
            epi_lines.append(f"                            float uv = clamp(u_{mm}_{nn}[4u + j] + bu_v[j], -{lim_s}, {lim_s});")
            epi_lines.append(f"                            op1[j] = bfloat((uv + 1.0f) * (gv / (1.0f + metal::exp(-gv * {alp_s}))));")
            epi_lines.append("                        }")
            epi_lines.append("                    }")
            epi_lines.append("                }")
            epi_lines.append("            }")
        epi_lines.append("        }")
    epilogue = "\n".join(epi_lines)

    return f"""
    constexpr int BM = {bm};
    constexpr short SM = {sm};
    const uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= TileCount[0]) return;
    const uint col0 = threadgroup_position_in_grid.x * {bn_eff}u;
    if (col0 >= {d_ff}u) return;

    const uint ti = tile_idx * 3u;
    const uint exp_id  = TileMeta[ti + 0u];
    const uint m_start = TileMeta[ti + 1u];
    const uint m_cnt   = TileMeta[ti + 2u];

    const uint tid = thread_index_in_threadgroup;
    const ushort simd_lid = thread_index_in_simdgroup;
    const uint simd_gid = simdgroup_index_in_threadgroup;

    threadgroup bfloat Ws[{ws_rows} * {NAX_BK_PAD}];
    threadgroup uint tg_toks[BM];
    for (uint i = tid; i < (uint)BM; i += {threads}u) {{
        tg_toks[i] = (i < m_cnt) ? TokIdx[m_start + i] : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short tm = SM * short(simd_gid);
    const short sgp_sm = short(clamp(int(m_cnt) - int(tm), 0, int(SM)));
    const bool sg_active = (sgp_sm > 0);
    const short2 sc_coord = mx_nax_get_coord(simd_lid);

{d_decls}
    const uint wr = tid >> 1;
    const uint half_idx = tid & 1u;
    const bool is_up = (wr >= {bn_eff}u);
    const uint col_loc = is_up ? (wr - {bn_eff}u) : wr;
    const uint col_g = col0 + col_loc;
    const bool col_valid = (col_g < {d_ff}u);
    const uint row_gu = (is_up ? {d_ff}u : 0u) + (col_valid ? col_g : 0u);
    const size_t w_row_base = ((size_t)exp_id * {d_ff_2}u + row_gu) * {ng_h}u;
    threadgroup bfloat* dst_w = Ws + wr * {NAX_BK_PAD}u + half_idx * 32u;

    MX_NAX_NO_UNROLL
    for (uint gk = 0u; gk < {nk64}u; ++gk) {{
        const uint k_off = gk << 6;
        if (col_valid) {{
            const size_t gidx = w_row_base + (gk << 1) + half_idx;
            const uint4 w4 = mx_nax_load_mxfp4_block(Wgu, gidx);
            mxfp4_decode_32_bf16_tg(w4, Sgu[gidx], dst_w);
        }} else {{
            threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
            wd4[0] = uint4(0u); wd4[1] = uint4(0u); wd4[2] = uint4(0u); wd4[3] = uint4(0u);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {{
{mma_body}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (sg_active) {{
        const size_t b_base = (size_t)exp_id * {d_ff_2}u;
{epilogue}
    }}
"""


def _render_moe_dn_naxtile_source(
    spec: KernelSpec,
    *,
    bm: int,
    bn: int = 64,
    wm: int = 2,
    wn: int = 2,
    relaxed: bool = True,
) -> str:
    """Render zero-`tg_x` exact-`bfloat` `BK=64` fused Down+Bias+Weighted-Scatter `NAXTile` kernel (`9.0 KiB` `Ws`)."""
    h_dim = spec.hidden_size
    d_ff = spec.intermediate_size
    sm = bm // wm
    sn = bn // wn
    tm = sm // 16
    tn = sn // 16
    ng_d = d_ff // 32
    nk64 = d_ff // 64
    rel_str = "true" if relaxed else "false"

    d_decls = "\n".join(
        f"    metal::vec<float, 8> d_{mm}_{nn} = metal::vec<float, 8>(0.0f);"
        for mm in range(tm)
        for nn in range(tn)
    )
    use_kk1_loop = (tm * tn) >= 4

    def _emit_mma(aligned_x: bool) -> str:
        lines: list[str] = []
        if use_kk1_loop:
            lines.append("            MX_NAX_NO_UNROLL")
            lines.append("            for (int kk1 = 0; kk1 < 64; kk1 += 32) {")
            for mm in range(tm):
                for kk in range(2):
                    lines.append(f"                metal::vec<bfloat, 8> a_{mm}_{kk};")
                    if aligned_x:
                        lines.append(
                            f"                mx_nax_frag_load_dev_aligned<bfloat>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + uint(kk1)), {d_ff}, "
                            f"sc_coord, short({mm * 16}), short({kk * 16}));"
                        )
                    else:
                        lines.append(
                            f"                mx_nax_frag_load_dev_rows<bfloat>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + uint(kk1)), {d_ff}, "
                            f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                        )
            for nn in range(tn):
                for kk in range(2):
                    lines.append(f"                metal::vec<bfloat, 8> b_{nn}_{kk};")
                    lines.append(
                        f"                mx_nax_frag_load_tg<bfloat, {NAX_BK_PAD}>("
                        f"b_{nn}_{kk}, Ws + (int(tn_off) * {NAX_BK_PAD}) + kk1, "
                        f"sc_coord, short({nn * 16}), short({kk * 16}));"
                    )
            for mm in range(tm):
                for nn in range(0, tn, 2):
                    for kk in range(2):
                        lines.append(
                            f"                mx_nax_mma_16x32x16<bfloat, bfloat, {rel_str}>("
                            f"d_{mm}_{nn}, d_{mm}_{nn + 1}, a_{mm}_{kk}, b_{nn}_{kk}, b_{nn + 1}_{kk});"
                        )
            lines.append("            }")
            return "\n".join(lines)

        for ks in (0, 32):
            lines.append("            {")
            for mm in range(tm):
                for kk in range(2):
                    lines.append(f"                metal::vec<bfloat, 8> a_{mm}_{kk};")
                    if aligned_x:
                        lines.append(
                            f"                mx_nax_frag_load_dev_aligned<bfloat>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + {ks}u), {d_ff}, "
                            f"sc_coord, short({mm * 16}), short({kk * 16}));"
                        )
                    else:
                        lines.append(
                            f"                mx_nax_frag_load_dev_rows<bfloat>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + {ks}u), {d_ff}, "
                            f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                        )
            for nn in range(tn):
                for kk in range(2):
                    lines.append(f"                metal::vec<bfloat, 8> b_{nn}_{kk};")
                    lines.append(
                        f"                mx_nax_frag_load_tg<bfloat, {NAX_BK_PAD}>("
                        f"b_{nn}_{kk}, Ws + (int(tn_off) * {NAX_BK_PAD}) + {ks}, "
                        f"sc_coord, short({nn * 16}), short({kk * 16}));"
                    )
            for mm in range(tm):
                for nn in range(0, tn, 2):
                    for kk in range(2):
                        lines.append(
                            f"                mx_nax_mma_16x32x16<bfloat, bfloat, {rel_str}>("
                            f"d_{mm}_{nn}, d_{mm}_{nn + 1}, a_{mm}_{kk}, b_{nn}_{kk}, b_{nn + 1}_{kk});"
                        )
            lines.append("            }")
        return "\n".join(lines)

    mma_aligned = _emit_mma(aligned_x=True)
    mma_tail = _emit_mma(aligned_x=False)

    epi_lines: list[str] = []
    for nn in range(tn):
        epi_lines.append("        {")
        epi_lines.append(f"            const uint c0 = col0 + uint(tn_off) + uint(sc_coord.x) + {nn * 16}u;")
        epi_lines.append("            float bd_v[4];")
        epi_lines.append("            MX_NAX_UNROLL")
        epi_lines.append("            for (uint j = 0u; j < 4u; ++j) {")
        epi_lines.append(f"                bd_v[j] = (c0 + j < {h_dim}u) ? float(Bdn[b_base + c0 + j]) : 0.0f;")
        epi_lines.append("            }")
        for mm in range(tm):
            epi_lines.append("            {")
            epi_lines.append(f"                const short r0 = sc_coord.y + short({mm * 16});")
            epi_lines.append("                const short r1 = r0 + 8;")
            epi_lines.append("                if (r0 < sgp_sm) {")
            epi_lines.append("                    const uint mr = m_start + uint(tm + r0);")
            epi_lines.append("                    const float rw = float(RWeights[mr]);")
            epi_lines.append("                    const uint slot = SlotIdx[mr];")
            epi_lines.append(f"                    device float* op0 = YSlots + (size_t)slot * {h_dim}u + c0;")
            epi_lines.append("                    MX_NAX_UNROLL")
            epi_lines.append("                    for (uint j = 0u; j < 4u; ++j) {")
            epi_lines.append(f"                        if (c0 + j < {h_dim}u) op0[j] = (d_{mm}_{nn}[j] + bd_v[j]) * rw;")
            epi_lines.append("                    }")
            epi_lines.append("                }")
            epi_lines.append("                if (r1 < sgp_sm) {")
            epi_lines.append("                    const uint mr = m_start + uint(tm + r1);")
            epi_lines.append("                    const float rw = float(RWeights[mr]);")
            epi_lines.append("                    const uint slot = SlotIdx[mr];")
            epi_lines.append(f"                    device float* op1 = YSlots + (size_t)slot * {h_dim}u + c0;")
            epi_lines.append("                    MX_NAX_UNROLL")
            epi_lines.append("                    for (uint j = 0u; j < 4u; ++j) {")
            epi_lines.append(f"                        if (c0 + j < {h_dim}u) op1[j] = (d_{mm}_{nn}[4u + j] + bd_v[j]) * rw;")
            epi_lines.append("                    }")
            epi_lines.append("                }")
            epi_lines.append("            }")
        epi_lines.append("        }")
    epilogue = "\n".join(epi_lines)

    return f"""
    constexpr int BM = {bm};
    constexpr int BN = {bn};
    constexpr short SM = {sm};
    constexpr short SN = {sn};

    const uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= TileCount[0]) return;
    const uint col0 = threadgroup_position_in_grid.x * (uint)BN;
    if (col0 >= {h_dim}u) return;

    const uint ti = tile_idx * 3u;
    const uint exp_id  = TileMeta[ti + 0u];
    const uint m_start = TileMeta[ti + 1u];
    const uint m_cnt   = TileMeta[ti + 2u];

    const uint tid = thread_index_in_threadgroup;
    const ushort simd_lid = thread_index_in_simdgroup;
    const uint simd_gid = simdgroup_index_in_threadgroup;

    threadgroup bfloat Ws[BN * {NAX_BK_PAD}];

    const short tm = SM * short(simd_gid / {wn}u);
    const short tn_off = SN * short(simd_gid % {wn}u);
    const short sgp_sm = short(clamp(int(m_cnt) - int(tm), 0, int(SM)));
    const short sgp_sn = short(clamp(int({h_dim}) - int(col0 + uint(tn_off)), 0, int(SN)));
    const bool sg_active = (sgp_sm > 0) && (sgp_sn > 0);
    const short2 sc_coord = mx_nax_get_coord(simd_lid);

    auto x_sg = MidOut + (size_t)(m_start + uint(tm)) * {d_ff}u;
{d_decls}
    const uint wr = tid >> 1;
    const uint half_idx = tid & 1u;
    const uint col_g = col0 + wr;
    const bool col_valid = (col_g < {h_dim}u);
    const size_t w_row_base = ((size_t)exp_id * {h_dim}u + (col_valid ? col_g : 0u)) * {ng_d}u;
    threadgroup bfloat* dst_w = Ws + wr * {NAX_BK_PAD}u + half_idx * 32u;

    const bool tgp_aligned = (m_cnt == (uint)BM) && (col0 + (uint)BN <= {h_dim}u);
    if (tgp_aligned) {{
        MX_NAX_NO_UNROLL
        for (uint gk = 0u; gk < {nk64}u; ++gk) {{
            const uint k_off = gk << 6;
            if (col_valid) {{
                const size_t gidx = w_row_base + (gk << 1) + half_idx;
                const uint4 w4 = mx_nax_load_mxfp4_block(Wdn, gidx);
                mxfp4_decode_32_bf16_tg(w4, Sdn[gidx], dst_w);
            }} else {{
                threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
                wd4[0] = uint4(0u); wd4[1] = uint4(0u); wd4[2] = uint4(0u); wd4[3] = uint4(0u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{mma_aligned}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }} else {{
        MX_NAX_NO_UNROLL
        for (uint gk = 0u; gk < {nk64}u; ++gk) {{
            const uint k_off = gk << 6;
            if (col_valid) {{
                const size_t gidx = w_row_base + (gk << 1) + half_idx;
                const uint4 w4 = mx_nax_load_mxfp4_block(Wdn, gidx);
                mxfp4_decode_32_bf16_tg(w4, Sdn[gidx], dst_w);
            }} else {{
                threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
                wd4[0] = uint4(0u); wd4[1] = uint4(0u); wd4[2] = uint4(0u); wd4[3] = uint4(0u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {{
{mma_tail}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}

    if (sg_active) {{
        const size_t b_base = (size_t)exp_id * {h_dim}u;
{epilogue}
    }}
"""


def _render_hydragen_p1_nax_source(
    spec: KernelSpec,
    *,
    num_sgs: int = 4,
    relaxed: bool = True,
) -> str:
    """Render Apple10 NAX `16x32x16` FlashAttention P1 kernel (13 KiB threadgroup memory, in-register online softmax)."""
    n_q = spec.num_attention_heads
    threads = num_sgs * 32
    b_per_tg = num_sgs * 2
    ld_k = 72
    ld_v = 36
    ld_q = 32
    rel_str = "true" if relaxed else "false"
    return f"""
    const uint B     = Params[0];
    const uint L_sys = Params[1];
    const float scale = as_type<float>(Params[2]);

    const uint hkv   = threadgroup_position_in_grid.y;
    const uint b_tg0 = threadgroup_position_in_grid.x * {b_per_tg}u;
    const uint tid   = thread_index_in_threadgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;

    const uint b_sg0 = b_tg0 + sg_id * 2u;
    const short2 sc = mx_nax_get_coord(lane);
    const uint r0_loc = uint(sc.y);
    const uint b0 = b_sg0;
    const uint b1 = b_sg0 + 1u;
    const bool b0_valid = (b0 < B);
    const bool b1_valid = (b1 < B);
    const uint hq = hkv * 8u + r0_loc;

    // Stage the upper half of each query once to limit live registers across K/V tiles.
    threadgroup half Qs_hi[{num_sgs} * 16 * {ld_q}];
    metal::vec<half, 8> q_0, q_1;
    const size_t q0_base = ((size_t)(b0_valid ? b0 : 0u) * {n_q}u + hq) * 64u;
    const size_t q1_base = ((size_t)(b1_valid ? b1 : 0u) * {n_q}u + hq) * 64u;
    {{
        const uint c_base = uint(sc.x);
        const half4 v00 = b0_valid ? mx_nax_load4<half>(Q + q0_base + c_base +  0u) : half4(0.0h);
        const half4 v10 = b1_valid ? mx_nax_load4<half>(Q + q1_base + c_base +  0u) : half4(0.0h);
        q_0[0] = v00[0]; q_0[1] = v00[1]; q_0[2] = v00[2]; q_0[3] = v00[3];
        q_0[4] = v10[0]; q_0[5] = v10[1]; q_0[6] = v10[2]; q_0[7] = v10[3];

        const half4 v01 = b0_valid ? mx_nax_load4<half>(Q + q0_base + c_base + 16u) : half4(0.0h);
        const half4 v11 = b1_valid ? mx_nax_load4<half>(Q + q1_base + c_base + 16u) : half4(0.0h);
        q_1[0] = v01[0]; q_1[1] = v01[1]; q_1[2] = v01[2]; q_1[3] = v01[3];
        q_1[4] = v11[0]; q_1[5] = v11[1]; q_1[6] = v11[2]; q_1[7] = v11[3];

        threadgroup half* qs_sg = Qs_hi + simdgroup_index_in_threadgroup * (16u * {ld_q}u);
        for (uint idx = uint(lane); idx < 128u; idx += 32u) {{
            const uint r = idx >> 3;
            const uint c_loc = (idx & 7u) << 2;
            const bool is_b1 = (r >= 8u);
            const bool b_ok = is_b1 ? b1_valid : b0_valid;
            const uint bi = is_b1 ? b1 : b0;
            const uint hqi = hkv * 8u + (r & 7u);
            const size_t q_off = ((size_t)(b_ok ? bi : 0u) * {n_q}u + hqi) * 64u + 32u + c_loc;
            *reinterpret_cast<threadgroup half4*>(qs_sg + r * {ld_q}u + c_loc)
                = b_ok ? mx_nax_load4<half>(Q + q_off) : half4(0.0h);
        }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half Ks[32 * {ld_k}];
    threadgroup half Vs_T[64 * {ld_v}];

    metal::vec<float, 8> o_0 = metal::vec<float, 8>(0.0f);
    metal::vec<float, 8> o_1 = metal::vec<float, 8>(0.0f);
    metal::vec<float, 8> o_2 = metal::vec<float, 8>(0.0f);
    metal::vec<float, 8> o_3 = metal::vec<float, 8>(0.0f);

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const size_t kv_base = (size_t)hkv * L_sys * 64u;

    MX_NAX_NO_UNROLL
    for (uint t0 = 0u; t0 < L_sys; t0 += 32u) {{
        const uint valid_t = min(32u, L_sys - t0);
        for (uint idx = tid; idx < 256u; idx += {threads}u) {{
            const uint r = idx >> 3;
            const uint c = (idx & 7u) << 3;
            if (r < valid_t) {{
                const size_t off = kv_base + (size_t)(t0 + r) * 64u + c;
                const half4 k_lo = mx_nax_load4<half>(K_sys + off);
                const half4 k_hi = mx_nax_load4<half>(K_sys + off + 4u);
                *reinterpret_cast<threadgroup half4*>(Ks + r * {ld_k}u + c)      = k_lo;
                *reinterpret_cast<threadgroup half4*>(Ks + r * {ld_k}u + c + 4u) = k_hi;

                const half4 v_lo = mx_nax_load4<half>(V_sys + off);
                const half4 v_hi = mx_nax_load4<half>(V_sys + off + 4u);
                Vs_T[(c + 0u) * {ld_v}u + r] = v_lo[0];
                Vs_T[(c + 1u) * {ld_v}u + r] = v_lo[1];
                Vs_T[(c + 2u) * {ld_v}u + r] = v_lo[2];
                Vs_T[(c + 3u) * {ld_v}u + r] = v_lo[3];
                Vs_T[(c + 4u) * {ld_v}u + r] = v_hi[0];
                Vs_T[(c + 5u) * {ld_v}u + r] = v_hi[1];
                Vs_T[(c + 6u) * {ld_v}u + r] = v_hi[2];
                Vs_T[(c + 7u) * {ld_v}u + r] = v_hi[3];
            }} else {{
                *reinterpret_cast<threadgroup half4*>(Ks + r * {ld_k}u + c)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(Ks + r * {ld_k}u + c + 4u) = half4(0.0h);
                MX_NAX_UNROLL
                for (uint d = 0u; d < 8u; ++d) {{
                    Vs_T[(c + d) * {ld_v}u + r] = half(0.0h);
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        metal::vec<float, 8> s_0 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> s_1 = metal::vec<float, 8>(0.0f);
        {{
            metal::vec<half, 8> k0, k1;
            mx_nax_frag_load_tg<half, {ld_k}>(k0, Ks, sc, short(0),  short(0));
            mx_nax_frag_load_tg<half, {ld_k}>(k1, Ks, sc, short(16), short(0));
            mx_nax_mma_16x32x16<half, half, {rel_str}>(s_0, s_1, q_0, k0, k1);

            mx_nax_frag_load_tg<half, {ld_k}>(k0, Ks, sc, short(0),  short(16));
            mx_nax_frag_load_tg<half, {ld_k}>(k1, Ks, sc, short(16), short(16));
            mx_nax_mma_16x32x16<half, half, {rel_str}>(s_0, s_1, q_1, k0, k1);

            const threadgroup half* qs_sg = Qs_hi + sg_id * (16u * {ld_q}u);
            {{
                metal::vec<half, 8> qt;
                mx_nax_frag_load_tg<half, {ld_q}>(qt, qs_sg, sc, short(0), short(0));
                mx_nax_frag_load_tg<half, {ld_k}>(k0, Ks, sc, short(0),  short(32));
                mx_nax_frag_load_tg<half, {ld_k}>(k1, Ks, sc, short(16), short(32));
                mx_nax_mma_16x32x16<half, half, {rel_str}>(s_0, s_1, qt, k0, k1);
            }}
            {{
                metal::vec<half, 8> qt;
                mx_nax_frag_load_tg<half, {ld_q}>(qt, qs_sg, sc, short(0), short(16));
                mx_nax_frag_load_tg<half, {ld_k}>(k0, Ks, sc, short(0),  short(48));
                mx_nax_frag_load_tg<half, {ld_k}>(k1, Ks, sc, short(16), short(48));
                mx_nax_mma_16x32x16<half, half, {rel_str}>(s_0, s_1, qt, k0, k1);
            }}
        }}

        const uint col_lo = uint(sc.x);
        const uint col_hi = col_lo + 16u;
        float bm0 = -1e30f;
        float bm1 = -1e30f;
        MX_NAX_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
            const bool v_lo = (col_lo + j < valid_t);
            const bool v_hi = (col_hi + j < valid_t);
            s_0[j]      = v_lo ? (s_0[j]      * scale) : -1e30f;
            s_0[4u + j] = v_lo ? (s_0[4u + j] * scale) : -1e30f;
            s_1[j]      = v_hi ? (s_1[j]      * scale) : -1e30f;
            s_1[4u + j] = v_hi ? (s_1[4u + j] * scale) : -1e30f;
            bm0 = max(bm0, max(s_0[j], s_1[j]));
            bm1 = max(bm1, max(s_0[4u + j], s_1[4u + j]));
        }}
        bm0 = max(bm0, simd_shuffle_xor(bm0, 1));
        bm0 = max(bm0, simd_shuffle_xor(bm0, 8));
        bm1 = max(bm1, simd_shuffle_xor(bm1, 1));
        bm1 = max(bm1, simd_shuffle_xor(bm1, 8));

        const float nm0 = max(m0, bm0);
        const float nm1 = max(m1, bm1);
        const float al0 = (l0 > 0.0f) ? metal::exp(m0 - nm0) : 1.0f;
        const float al1 = (l1 > 0.0f) ? metal::exp(m1 - nm1) : 1.0f;

        MX_NAX_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
            o_0[j] *= al0; o_0[4u + j] *= al1;
            o_1[j] *= al0; o_1[4u + j] *= al1;
            o_2[j] *= al0; o_2[4u + j] *= al1;
            o_3[j] *= al0; o_3[4u + j] *= al1;
        }}

        metal::vec<half, 8> p_0, p_1;
        float bl0 = 0.0f;
        float bl1 = 0.0f;
        MX_NAX_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
            const bool v_lo = (col_lo + j < valid_t);
            const bool v_hi = (col_hi + j < valid_t);
            float e0_lo = v_lo ? metal::exp(s_0[j]      - nm0) : 0.0f;
            float e1_lo = v_lo ? metal::exp(s_0[4u + j] - nm1) : 0.0f;
            float e0_hi = v_hi ? metal::exp(s_1[j]      - nm0) : 0.0f;
            float e1_hi = v_hi ? metal::exp(s_1[4u + j] - nm1) : 0.0f;
            p_0[j]      = half(e0_lo);
            p_0[4u + j] = half(e1_lo);
            p_1[j]      = half(e0_hi);
            p_1[4u + j] = half(e1_hi);
            bl0 += e0_lo + e0_hi;
            bl1 += e1_lo + e1_hi;
        }}
        bl0 += simd_shuffle_xor(bl0, 1);
        bl0 += simd_shuffle_xor(bl0, 8);
        bl1 += simd_shuffle_xor(bl1, 1);
        bl1 += simd_shuffle_xor(bl1, 8);

        l0 = l0 * al0 + bl0;
        l1 = l1 * al1 + bl1;
        m0 = nm0;
        m1 = nm1;

        {{
            metal::vec<half, 8> v0, v1;
            mx_nax_frag_load_tg<half, {ld_v}>(v0, Vs_T, sc, short(0),  short(0));
            mx_nax_frag_load_tg<half, {ld_v}>(v1, Vs_T, sc, short(16), short(0));
            mx_nax_mma_16x32x16<half, half, {rel_str}>(o_0, o_1, p_0, v0, v1);

            mx_nax_frag_load_tg<half, {ld_v}>(v0, Vs_T, sc, short(32), short(0));
            mx_nax_frag_load_tg<half, {ld_v}>(v1, Vs_T, sc, short(48), short(0));
            mx_nax_mma_16x32x16<half, half, {rel_str}>(o_2, o_3, p_0, v0, v1);

            mx_nax_frag_load_tg<half, {ld_v}>(v0, Vs_T, sc, short(0),  short(16));
            mx_nax_frag_load_tg<half, {ld_v}>(v1, Vs_T, sc, short(16), short(16));
            mx_nax_mma_16x32x16<half, half, {rel_str}>(o_0, o_1, p_1, v0, v1);

            mx_nax_frag_load_tg<half, {ld_v}>(v0, Vs_T, sc, short(32), short(16));
            mx_nax_frag_load_tg<half, {ld_v}>(v1, Vs_T, sc, short(48), short(16));
            mx_nax_mma_16x32x16<half, half, {rel_str}>(o_2, o_3, p_1, v0, v1);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (sc.x == 0) {{
        if (b0_valid) LSE_sys[(size_t)b0 * {n_q}u + hq] = m0 + metal::log(max(l0, 1e-30f));
        if (b1_valid) LSE_sys[(size_t)b1 * {n_q}u + hq] = m1 + metal::log(max(l1, 1e-30f));
    }}

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint c_out = uint(sc.x);
    if (b0_valid) {{
        device half* op0 = O_sys + ((size_t)b0 * {n_q}u + hq) * 64u + c_out;
        MX_NAX_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
            op0[ 0u + j] = half(o_0[j] * inv_l0);
            op0[16u + j] = half(o_1[j] * inv_l0);
            op0[32u + j] = half(o_2[j] * inv_l0);
            op0[48u + j] = half(o_3[j] * inv_l0);
        }}
    }}
    if (b1_valid) {{
        device half* op1 = O_sys + ((size_t)b1 * {n_q}u + hq) * 64u + c_out;
        MX_NAX_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
            op1[ 0u + j] = half(o_0[4u + j] * inv_l1);
            op1[16u + j] = half(o_1[4u + j] * inv_l1);
            op1[32u + j] = half(o_2[4u + j] * inv_l1);
            op1[48u + j] = half(o_3[4u + j] * inv_l1);
        }}
    }}
"""


def render_apple10_nax_kernel_sources(spec: KernelSpec) -> dict[str, dict[str, Any]]:
    """Render Apple10+ (M5+) Metal 4 NAXTile MXFP4 MoE & Hydragen P1 kernel specs."""
    spec.validate()
    nax_hdr = build_apple10_nax_header()
    out: dict[str, dict[str, Any]] = {
        "hydragen_p1_nax": {
            "input_names": ["Q", "K_sys", "V_sys", "Params"],
            "output_names": ["O_sys", "LSE_sys"],
            "header": nax_hdr,
            "source": _render_hydragen_p1_nax_source(spec, num_sgs=4, relaxed=True),
            "ensure_row_contiguous": True,
        },
    }
    if spec.hidden_size % 64 == 0 and spec.intermediate_size % 64 == 0:
        out["moe_build_nax_tiles"] = {
            "input_names": ["Inds", "Scores", "Params"],
            "output_names": ["TokIdx", "SlotIdx", "RWeights", "TileMeta", "TileCount"],
            "header": nax_hdr,
            "source": _render_moe_build_nax_tiles_source(spec.num_local_experts),
            "ensure_row_contiguous": True,
        }
        out["moe_gu_swiglu_nax_bm32_bn16"] = {
            "input_names": ["X", "TokIdx", "Wgu", "Sgu", "Bgu", "TileMeta", "TileCount"],
            "output_names": ["MidOut"],
            "header": nax_hdr,
            "source": _render_moe_gu_swiglu_naxtile_source(spec, bm=32, bn_eff=16, wm=2, relaxed=True),
            "ensure_row_contiguous": True,
        }
        out["moe_dn_nax_bm32"] = {
            "input_names": ["MidOut", "SlotIdx", "RWeights", "Wdn", "Sdn", "Bdn", "TileMeta", "TileCount"],
            "output_names": ["YSlots"],
            "header": nax_hdr,
            "source": _render_moe_dn_naxtile_source(spec, bm=32, bn=64, wm=2, wn=2, relaxed=True),
            "ensure_row_contiguous": True,
        }
        out["moe_gu_swiglu_nax_bm64_bn32"] = {
            "input_names": ["X", "TokIdx", "Wgu", "Sgu", "Bgu", "TileMeta", "TileCount"],
            "output_names": ["MidOut"],
            "header": nax_hdr,
            "source": _render_moe_gu_swiglu_naxtile_source(spec, bm=64, bn_eff=32, wm=4, relaxed=True),
            "ensure_row_contiguous": True,
        }
        out["moe_dn_nax_bm64"] = {
            "input_names": ["MidOut", "SlotIdx", "RWeights", "Wdn", "Sdn", "Bdn", "TileMeta", "TileCount"],
            "output_names": ["YSlots"],
            "header": nax_hdr,
            "source": _render_moe_dn_naxtile_source(spec, bm=64, bn=64, wm=2, wn=2, relaxed=True),
            "ensure_row_contiguous": True,
        }
    return out


def build_kernels(
    spec: KernelSpec | None = None,
    *,
    include_apple10_nax: bool = False,
) -> dict[str, Any]:
    """Compile and return all `mx.fast.metal_kernel` handles for `spec`."""
    import mlx.core as mx

    eff = spec or KernelSpec()
    specs = render_kernel_sources(eff, include_apple10_nax=bool(include_apple10_nax))
    return {
        name: mx.fast.metal_kernel(
            name=name,
            input_names=cfg["input_names"],
            output_names=cfg["output_names"],
            header=cfg["header"],
            source=cfg["source"],
            ensure_row_contiguous=bool(cfg.get("ensure_row_contiguous", True)),
        )
        for name, cfg in specs.items()
    }


__all__ = [
    "KernelSpec",
    "MOE_NAX_BM64_MIN_TOKENS",
    "MOE_NAX_MIN_TOKENS",
    "NAX_BK",
    "NAX_BK_PAD",
    "build_apple10_nax_header",
    "build_kernels",
    "build_metal_header",
    "max_nax_tiles",
    "render_apple10_nax_kernel_sources",
    "render_kernel_sources",
]
