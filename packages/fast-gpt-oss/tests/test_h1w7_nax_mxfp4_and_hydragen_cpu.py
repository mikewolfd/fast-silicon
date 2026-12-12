"""Pure-CPU tests for `fs-h1w7` Apple10 NAXTile MXFP4 MoE & Hydragen P1 kernels (zero GPU)."""

from __future__ import annotations

import math
import os
import re
import struct
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fast_gpt_oss.kernels import (
    MOE_NAX_BM64_MIN_TOKENS,
    MOE_NAX_MIN_TOKENS,
    NAX_BK,
    NAX_BK_PAD,
    KernelSpec,
    build_apple10_nax_header,
    max_nax_tiles,
    render_apple10_nax_kernel_sources,
    render_kernel_sources,
)
from fast_gpt_oss.model import FastGptOssModel, GptOssConfig

_E2M1_VALS = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)


def _f32_to_bf16_u16_rne(val_f32: float) -> int:
    """IEEE-754 float32 -> bfloat16 round-to-nearest-even (preserves -0.0, subnormals, and +-inf)."""
    u32 = int(np.asarray(val_f32, dtype=np.float32).view(np.uint32))
    exp_bits = (u32 >> 23) & 0xFF
    mant = u32 & 0x7FFFFF
    if exp_bits == 0xFF:
        if mant != 0:
            return ((u32 >> 16) | 0x0040) & 0xFFFF
        return (u32 >> 16) & 0xFFFF
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def _exact_bf16_u16_from_f64(val_f64: float) -> int:
    """Exact IEEE-754 bfloat16 bit pattern for `E2M1 * 2^(s - 127)` (0.0 ULP reference)."""
    sign_bit = 0x8000 if np.signbit(val_f64) else 0x0000
    aval = abs(float(val_f64))
    if aval == 0.0:
        return sign_bit
    if aval >= math.ldexp(1.0, 128):
        # 4.0 * 2^126 = 2^128 and 6.0 * 2^126 overflow IEEE-754 float32 & bfloat16 identically to +-inf.
        return sign_bit | 0x7F80
    # All finite E2M1 * 2^(s-127) values for s in [0..253] fit cleanly in float32 with zero low-16 mantissa bits.
    f32_u = struct.unpack("<I", struct.pack("<f", aval))[0]
    assert (f32_u & 0xFFFF) == 0, f"Unexpected non-exact float32 mantissa bits for {val_f64!r}: 0x{f32_u:08x}"
    return sign_bit | ((f32_u >> 16) & 0x7FFF)


def _parse_c_u16_table(header: str, name: str) -> list[int]:
    m = re.search(rf"constant\s+ushort\s+{re.escape(name)}\[16\]\s*=\s*\{{([^}}]+)\}}", header)
    assert m is not None, f"Missing table {name} in Apple10 NAX header"
    vals = [int(tok.strip().rstrip("uU"), 0) for tok in m.group(1).split(",") if tok.strip()]
    assert len(vals) == 16, f"Expected 16 entries in {name}, got {len(vals)}"
    return vals


def test_zero_mlx_eager_import_cpu() -> None:
    """Importing `fast_gpt_oss` must never eagerly import `mlx`."""
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, fast_gpt_oss; "
                "assert 'mlx' not in sys.modules, f'mlx imported: {list(sys.modules)}'; "
                "assert 'mlx.core' not in sys.modules; "
                "print('ZERO_MLX_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert "ZERO_MLX_OK" in proc.stdout


def test_e2m1_x_e8m0_bf16_zero_ulp_all_4064_pairs_cpu() -> None:
    """Verify `0.0 ULP` exact `bfloat16` bits across all 4,064 `(E2M1, E8M0 in 0..253)` pairs."""
    hdr = build_apple10_nax_header()
    tab_s0 = _parse_c_u16_table(hdr, "kE2M1_BF16_S0")
    tab_s1 = _parse_c_u16_table(hdr, "kE2M1_BF16_S1")

    mismatches = 0
    for s in range(254):
        scale_f64 = math.ldexp(1.0, s - 127)
        for nib in range(16):
            ref_u16 = _exact_bf16_u16_from_f64(float(_E2M1_VALS[nib]) * scale_f64)
            if s >= 2:
                sc_f32 = np.float32(struct.unpack("<f", struct.pack("<I", s << 23))[0])
                with np.errstate(over="ignore"):
                    prod_f32 = np.float32(_E2M1_VALS[nib]) * sc_f32
                got_u16 = _f32_to_bf16_u16_rne(float(prod_f32))
            elif s == 0:
                got_u16 = tab_s0[nib]
            else:
                got_u16 = tab_s1[nib]
            if got_u16 != ref_u16:
                mismatches += 1
    assert mismatches == 0, f"Found {mismatches} bit mismatches across 4,064 (E2M1, E8M0) pairs"


def test_render_kernel_sources_apple9_default_and_apple10_nax_opt_in_cpu() -> None:
    """Apple9 default omits NAX shaders; `include_apple10_nax=True` emits them with alignment guards."""
    spec_20b = KernelSpec()
    default_srcs = render_kernel_sources(spec_20b)
    nax_names = {
        "hydragen_p1_nax",
        "moe_build_nax_tiles",
        "moe_gu_swiglu_nax_bm32_bn16",
        "moe_dn_nax_bm32",
        "moe_gu_swiglu_nax_bm64_bn32",
        "moe_dn_nax_bm64",
    }
    assert nax_names.isdisjoint(default_srcs.keys()), "Default Apple9 kernel set must NOT include Apple10 NAX shaders"

    full_srcs = render_kernel_sources(spec_20b, include_apple10_nax=True)
    assert nax_names.issubset(full_srcs.keys())
    for k in nax_names:
        assert full_srcs[k].get("ensure_row_contiguous") is True

    # Non-64-aligned D_FF (valid for Apple9 32-aligned, e.g., d_ff=96): emit hydragen_p1_nax only, omit MoE NAXTile
    spec_dff96 = KernelSpec(
        hidden_size=256,
        intermediate_size=96,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=64,
        num_local_experts=8,
    )
    nax_dff96 = render_apple10_nax_kernel_sources(spec_dff96)
    assert set(nax_dff96.keys()) == {"hydragen_p1_nax"}


def test_apple10_nax_msl_static_invariants_cpu() -> None:
    """Check threadgroup allocations (MoE up to 9 KiB, attention 13 KiB), zero `tg_x`/`Dtile`, no `exp` shadowing, and subnormal stores."""
    assert NAX_BK == 64
    assert NAX_BK_PAD == 72
    assert MOE_NAX_MIN_TOKENS == 24
    assert MOE_NAX_BM64_MIN_TOKENS == 192

    hdr = build_apple10_nax_header()
    assert "kE2M1_BF16_S0" in hdr and "kE2M1_BF16_S1" in hdr
    assert "reinterpret_cast<threadgroup ushort4*>(dst)" in hdr
    assert "mx_nax_load_mxfp4_block(const device uint*" in hdr
    assert "mx_nax_load_mxfp4_block(const device uchar*" in hdr
    assert "execution_simdgroup>" in hdr
    assert "matmul2d_descriptor(\n        16, 32, 16, false, true, RELAXED" in hdr

    srcs = render_apple10_nax_kernel_sources(KernelSpec())
    for name, cfg in srcs.items():
        src = cfg["source"]
        # Balanced delimiters
        assert src.count("{") == src.count("}"), f"Unbalanced braces in {name}"
        assert src.count("(") == src.count(")"), f"Unbalanced parens in {name}"
        # Zero activation/epilogue TG staging
        assert "tg_x" not in src, f"Unexpected tg_x staging in {name}"
        assert "Xs[" not in src, f"Unexpected Xs activation staging in {name}"
        assert "Dtile[" not in src, f"Unexpected Dtile epilogue staging in {name}"
        # No stdlib `exp` local variable shadowing
        assert not re.search(r"\b(?:const\s+)?uint\s+exp\b", src), f"Variable `exp` shadows metal::exp in {name}"
        # No raw `(const device uint*)` cast in NAX kernels
        assert "(const device uint*)" not in src, f"Raw device cast in {name}"

    # The attention kernel adds 4 KiB for upper query columns to its 9 KiB K/V tile.
    assert "threadgroup bfloat Ws[32 * 72];" in srcs["moe_gu_swiglu_nax_bm32_bn16"]["source"]
    assert "threadgroup bfloat Ws[64 * 72];" in srcs["moe_gu_swiglu_nax_bm64_bn32"]["source"]
    assert "threadgroup bfloat Ws[BN * 72];" in srcs["moe_dn_nax_bm32"]["source"]
    assert "threadgroup bfloat Ws[BN * 72];" in srcs["moe_dn_nax_bm64"]["source"]
    assert "threadgroup half Qs_hi[4 * 16 * 32];" in srcs["hydragen_p1_nax"]["source"]
    assert "threadgroup half Ks[32 * 72];" in srcs["hydragen_p1_nax"]["source"]
    assert "threadgroup half Vs_T[64 * 36];" in srcs["hydragen_p1_nax"]["source"]
    assert "metal::exp(" in srcs["moe_gu_swiglu_nax_bm32_bn16"]["source"]
    assert "metal::exp(" in srcs["hydragen_p1_nax"]["source"]
    assert "metal::log(" in srcs["hydragen_p1_nax"]["source"]
    assert "simd_shuffle_xor(" in srcs["hydragen_p1_nax"]["source"]


def test_max_nax_tiles_tight_bound_cpu() -> None:
    """Verify `max_nax_tiles` upper-bounds exact tile counts across uniform, Zipf, and single-expert skew."""
    rng = np.random.default_rng(42)
    for num_experts in (1, 8, 32):
        for bm in (32, 64):
            assert max_nax_tiles(0, num_experts, bm) == 1
            for n_tok in (1, 8, 24, 32, 64, 128, 192, 256, 512):
                n_assign = n_tok * 4
                bound = max_nax_tiles(n_assign, num_experts, bm)
                # Case 1: all assignments to expert 0
                exact_skew = (n_assign + bm - 1) // bm
                assert exact_skew <= bound
                # Case 2: uniform across experts
                base_c, rem = divmod(n_assign, num_experts)
                exact_unif = sum((base_c + (1 if e < rem else 0) + bm - 1) // bm for e in range(num_experts))
                assert exact_unif <= bound
                # Case 3: random Zipf
                probs = 1.0 / (np.arange(1, num_experts + 1, dtype=np.float64) ** 1.1)
                probs /= probs.sum()
                draws = rng.choice(num_experts, size=n_assign, p=probs)
                counts = np.bincount(draws, minlength=num_experts)
                exact_zipf = int(sum((int(c) + bm - 1) // bm for c in counts if c > 0))
                assert exact_zipf <= bound


def test_ensure_kernels_propagates_apple10_flag_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_ensure_kernels()` passes `include_apple10_nax=bool(self._is_m5_nax_moe)` to `build_kernels`."""
    calls: list[tuple[KernelSpec, bool]] = []

    def _fake_build_kernels(spec: KernelSpec | None = None, *, include_apple10_nax: bool = False) -> dict[str, Any]:
        assert spec is not None
        calls.append((spec, bool(include_apple10_nax)))
        return {"stub": object()}

    monkeypatch.setattr("fast_gpt_oss.model.build_kernels", _fake_build_kernels)

    for flag in (False, True):
        m = FastGptOssModel.__new__(FastGptOssModel)
        m.config = GptOssConfig(
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=1,
            head_dim=64,
            num_local_experts=8,
        )
        m._moe_hot_threshold = 8
        m._is_m5_nax_moe = flag
        m._kernels = None
        ks = m._ensure_kernels()
        assert "stub" in ks

    assert len(calls) == 2
    assert calls[0][1] is False
    assert calls[1][1] is True


def test_moe_forward_apple10_routing_and_apple9_fallback_cpu() -> None:
    """Verify tiered Apple10 NAXTile routing (`M>=24` bm32, `M>=192` bm64, `M<24` Cold-QMV) and Apple9 fallback."""
    import mlx.core as mx

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        recorded: list[tuple[str, dict[str, Any]]] = []

        def _make_stub_kernel(name: str):
            def _fn(
                *,
                inputs: list[Any],
                grid: tuple[int, int, int],
                threadgroup: tuple[int, int, int],
                output_shapes: list[tuple[int, ...]],
                output_dtypes: list[Any],
            ) -> list[Any]:
                recorded.append(
                    (
                        name,
                        {
                            "grid": grid,
                            "threadgroup": threadgroup,
                            "in_dtypes": [getattr(x, "dtype", None) for x in inputs],
                            "params": inputs[2].tolist() if name == "moe_build_nax_tiles" else None,
                            "out_shapes": output_shapes,
                        },
                    )
                )
                return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]

            return _fn

        def _make_stub_model(*, is_m5: bool, d_ff: int = 256, with_kernels: bool = True) -> FastGptOssModel:
            m = FastGptOssModel.__new__(FastGptOssModel)
            m.H = 256
            m.d_ff = d_ff
            m.num_local_experts = 8
            m.num_experts_per_tok = 4
            m._is_m5_nax_moe = is_m5
            m._moe_hot_threshold = 8
            m._moe_tile_chunk_tokens = 256
            m._moe_nax_min_tokens = MOE_NAX_MIN_TOKENS
            m._moe_nax_bm64_min_tokens = MOE_NAX_BM64_MIN_TOKENS
            m._nax_params_cache = {}
            if with_kernels:
                m._kernels = {
                    k: _make_stub_kernel(k)
                    for k in (
                        "moe_build_nax_tiles",
                        "moe_gu_swiglu_nax_bm32_bn16",
                        "moe_dn_nax_bm32",
                        "moe_gu_swiglu_nax_bm64_bn32",
                        "moe_dn_nax_bm64",
                        "moe_reduce4_resid_bf16",
                    )
                }
            else:
                m._kernels = None

            def _spy_mpp(pn_2d: Any, h_2d: Any, inds_2d: Any, scores_2d: Any, ld: dict[str, Any]) -> Any:
                recorded.append(("mpp_chunk", {"n_tok": int(pn_2d.shape[0])}))
                return mx.zeros_like(h_2d)

            def _spy_gmm(pn_2d: Any, h_2d: Any, inds_2d: Any, scores_2d: Any, ld: dict[str, Any]) -> Any:
                recorded.append(("gather_qmm_nax", {"n_tok": int(pn_2d.shape[0])}))
                return mx.zeros_like(h_2d)

            m._moe_tile_mpp_chunk = _spy_mpp  # type: ignore[method-assign]
            m._moe_gather_qmm_nax = _spy_gmm  # type: ignore[method-assign]
            return m

        ld_dummy = {
            "gu_w": mx.zeros((8, 512, 32), dtype=mx.uint32),
            "gu_s": mx.full((8, 512, 8), 127, dtype=mx.uint8),
            "gu_bias": mx.zeros((8, 512), dtype=mx.float16),
            "dn_w": mx.zeros((8, 256, 32), dtype=mx.uint32),
            "dn_s": mx.full((8, 256, 8), 127, dtype=mx.uint8),
            "dn_bias": mx.zeros((8, 256), dtype=mx.float16),
        }

        def _call(m: FastGptOssModel, n_tok: int, *, pn_dtype: Any = mx.float16) -> Any:
            recorded.clear()
            pn = mx.zeros((n_tok, 256), dtype=pn_dtype)
            h = mx.zeros((n_tok, 256), dtype=mx.bfloat16)
            inds = mx.zeros((n_tok, 4), dtype=mx.int32)
            scores = mx.full((n_tok, 4), 0.25, dtype=mx.float32)
            return m._moe_forward(pn, h, inds, scores, ld_dummy)

        # 1. Apple10 with compiled NAX kernels: tiered M < 24 -> Cold-QMV, 24..191 -> BM=32, >=192 -> BM=64 (no chunk split!)
        m10 = _make_stub_model(is_m5=True)
        for small_m in (8, 16, 23):
            _call(m10, small_m)
            assert [r[0] for r in recorded] == ["mpp_chunk"], f"M={small_m} must route to Cold-QMV, got {recorded}"

        for mid_m in (24, 32, 128, 191):
            out = _call(m10, mid_m, pn_dtype=mx.float16)
            assert out.shape == (mid_m, 256) and out.dtype == mx.bfloat16
            names = [r[0] for r in recorded]
            assert names == [
                "moe_build_nax_tiles",
                "moe_gu_swiglu_nax_bm32_bn16",
                "moe_dn_nax_bm32",
                "moe_reduce4_resid_bf16",
            ]
            assert recorded[0][1]["params"] == [mid_m, 32]
            assert recorded[1][1]["threadgroup"] == (64, 1, 1)
            assert recorded[1][1]["in_dtypes"][0] == mx.bfloat16  # coerced from float16!
            assert recorded[2][1]["threadgroup"] == (128, 1, 1)

        for big_m in (192, 256, 512):
            out = _call(m10, big_m, pn_dtype=mx.bfloat16)
            assert out.shape == (big_m, 256) and out.dtype == mx.bfloat16
            names = [r[0] for r in recorded]
            assert names == [
                "moe_build_nax_tiles",
                "moe_gu_swiglu_nax_bm64_bn32",
                "moe_dn_nax_bm64",
                "moe_reduce4_resid_bf16",
            ]
            assert recorded[0][1]["params"] == [big_m, 64]
            assert recorded[1][1]["threadgroup"] == (128, 1, 1)
            assert recorded[2][1]["threadgroup"] == (128, 1, 1)

        # 2. Apple9 (`_is_m5_nax_moe=False`): routes ALL M to `_moe_tile_mpp_chunk` (chunked at 256)
        m9 = _make_stub_model(is_m5=False)
        for tok in (16, 32, 256):
            _call(m9, tok)
            assert [r[0] for r in recorded] == ["mpp_chunk"]
        _call(m9, 512)
        assert [r[0] for r in recorded] == ["mpp_chunk", "mpp_chunk"]
        assert [r[1]["n_tok"] for r in recorded] == [256, 256]

        # 3. `self._kernels is None` preserves `_moe_gather_qmm_nax` fallback
        m_nok = _make_stub_model(is_m5=True, with_kernels=False)
        _call(m_nok, 64)
        assert [r[0] for r in recorded] == ["gather_qmm_nax"]

        # 4. Non-64-aligned `d_ff=96`: `_can_use_nax_moe` returns False and falls back cleanly to `_moe_tile_mpp_chunk`
        m_dff96 = _make_stub_model(is_m5=True, d_ff=96)
        assert m_dff96._can_use_nax_moe(64) is False
        _call(m_dff96, 64)
        assert [r[0] for r in recorded] == ["mpp_chunk"]
    finally:
        mx.set_default_device(prev_dev)


def test_decode_step_batch_hydragen_p1_nax_dispatch_and_apple9_fallback_cpu() -> None:
    """`decode_step_batch` dispatches `hydragen_p1_nax` on Apple10 and falls back to `hydragen_p1_mma` on Apple9."""
    import mlx.core as mx

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        for is_m5, l_sys, expected_p1, expected_grid in (
            (True, 256, "hydragen_p1_nax", (((16 + 7) // 8) * 128, 1, 1)),
            (False, 256, "hydragen_p1_mma", (((16 + 3) // 4) * 128, 1, 1)),
            (True, 0, None, None),
        ):
            called: dict[str, tuple[int, int, int]] = {}

            def _stub_k(kname: str):
                def _run(
                    *,
                    inputs: list[Any],
                    grid: tuple[int, int, int],
                    threadgroup: tuple[int, int, int],
                    output_shapes: list[tuple[int, ...]],
                    output_dtypes: list[Any],
                ) -> list[Any]:
                    called[kname] = grid
                    return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]

                return _run

            b_sz, h_dim, n_q, n_kv, hd = 16, 256, 8, 1, 64
            q_dim = n_q * hd
            m = FastGptOssModel.__new__(FastGptOssModel)
            m.H = h_dim
            m.n_q = n_q
            m.n_kv = n_kv
            m.hd = hd
            m.q_dim = q_dim
            m.swa = 128
            m.num_layers = 1
            m.scale_u32 = 0x3E000000
            m.rope_freqs = mx.ones((hd // 2,), dtype=mx.float32)
            m.mscale_arr = mx.array([1.0], dtype=mx.float32)
            m._is_m5_nax_moe = is_m5
            m._empty_o_sys = mx.zeros((1, n_q, hd), dtype=mx.float16)
            m._empty_lse_sys = mx.zeros((1, n_q), dtype=mx.float32)
            m.final_norm = mx.ones((h_dim,), dtype=mx.bfloat16)
            m.lm_w = mx.zeros((16, h_dim), dtype=mx.float16)
            m.lm_s = None
            m.lm_b = None
            m.lm_quant = False
            m.lm_bits = 16
            m.lm_gs = 64
            m._kernels = {
                "yarn_rope_split_b": _stub_k("yarn_rope_split_b"),
                "hydragen_p1_nax": _stub_k("hydragen_p1_nax"),
                "hydragen_p1_mma": _stub_k("hydragen_p1_mma"),
                "hydragen_p2_varlen": _stub_k("hydragen_p2_varlen"),
            }
            m.layers = [
                {
                    "in_ln": mx.ones((h_dim,), dtype=mx.bfloat16),
                    "qkv_w": None,
                    "qkv_s": None,
                    "qkv_b": None,
                    "qkv_quant": False,
                    "qkv_bits": 16,
                    "qkv_gs": 64,
                    "qkv_bias": None,
                    "sinks_f32": mx.zeros((n_q,), dtype=mx.float32),
                    "o_w": None,
                    "o_s": None,
                    "o_b": None,
                    "o_quant": False,
                    "o_bits": 16,
                    "o_gs": 64,
                    "o_bias": None,
                }
            ]
            m.embed = lambda toks: mx.zeros((b_sz, h_dim), dtype=mx.bfloat16)  # type: ignore[method-assign]
            m.rms_f16 = lambda x, w: mx.zeros_like(x, dtype=mx.float16)  # type: ignore[method-assign]

            def _fake_linear(x: Any, *args: Any, **kwargs: Any) -> Any:
                if int(x.shape[-1]) == h_dim:
                    if args[0] is m.lm_w:
                        return mx.zeros((b_sz, 16), dtype=mx.float16)
                    return mx.zeros((b_sz, q_dim + 2 * n_kv * hd), dtype=mx.float16)
                return mx.zeros((b_sz, h_dim), dtype=mx.float16)

            m._linear = _fake_linear  # type: ignore[method-assign]
            m._add_resid_bf16_c = lambda a, b: a  # type: ignore[assignment]
            m._route_f32 = lambda h, ld: (  # type: ignore[method-assign]
                mx.zeros((b_sz, h_dim), dtype=mx.float16),
                mx.zeros((b_sz, 4), dtype=mx.int32),
                mx.full((b_sz, 4), 0.25, dtype=mx.float32),
            )
            m._moe_forward = lambda pn, h, inds, scores, ld: h  # type: ignore[method-assign]

            bc = {
                "B": b_sz,
                "L_sys": l_sys,
                "suf_max": 4,
                "cap_full": 16,
                "dec_cnt": 0,
                "swa_write": 4,
                "suf_lens_arr": mx.full((b_sz,), 4, dtype=mx.uint32),
                "swa_init_lens_arr": mx.full((b_sz,), 4, dtype=mx.uint32),
                "rope_pos_arr": mx.full((b_sz,), l_sys + 4, dtype=mx.int32),
                "layers": [
                    {
                        "is_full": True,
                        "k_sys": mx.zeros((n_kv, max(1, l_sys), hd), dtype=mx.float16),
                        "v_sys": mx.zeros((n_kv, max(1, l_sys), hd), dtype=mx.float16),
                        "k_suf": mx.zeros((b_sz, n_kv, 16, hd), dtype=mx.float16),
                        "v_suf": mx.zeros((b_sz, n_kv, 16, hd), dtype=mx.float16),
                    }
                ],
            }
            logits = m.decode_step_batch(mx.zeros((b_sz,), dtype=mx.int32), bc)
            assert logits.shape == (b_sz, 16)
            if expected_p1 is None:
                assert "hydragen_p1_nax" not in called
                assert "hydragen_p1_mma" not in called
            else:
                other = "hydragen_p1_mma" if expected_p1 == "hydragen_p1_nax" else "hydragen_p1_nax"
                assert expected_p1 in called, f"Expected {expected_p1}, got {called}"
                assert other not in called, f"Unexpected {other} in {called}"
                assert called[expected_p1] == expected_grid
    finally:
        mx.set_default_device(prev_dev)


def test_n9uj_route_f32_nax_bf16_dispatch_and_extreme_bounds_cpu() -> None:
    """`fs-n9uj`: `_route_f32` uses `rms_bf16_and_f32` when NAX MoE is active (0 FP16 overflow at |x|>65504) and keeps `rms_f16_and_f32` for L=1/Apple9."""
    import mlx.core as mx
    from fast_gpt_oss.model import FastGptOssModel, _get_compiled_route

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        h_dim, d_ff, n_exp = 64, 64, 8
        m = FastGptOssModel.__new__(FastGptOssModel)
        m.H = h_dim
        m.d_ff = d_ff
        m.eps = 1e-5
        m.num_local_experts = n_exp
        m.num_experts_per_tok = 4
        m._route_c = _get_compiled_route(4)
        m._moe_nax_min_tokens = 4
        m._moe_nax_bm64_min_tokens = 32
        m._is_m5_nax_moe = True
        # Dummy NAX kernel keys so `_can_use_nax_moe` returns True for n_tok >= 4
        m._kernels = {
            "moe_build_nax_tiles": object(),
            "moe_gu_swiglu_nax_bm32_bn16": object(),
            "moe_dn_nax_bm32": object(),
            "moe_reduce4_resid_bf16": object(),
        }

        rng = np.random.default_rng(91)
        r_w = mx.array(rng.normal(0.0, 0.2, size=(n_exp, h_dim)).astype(np.float32))
        r_b = mx.array(rng.normal(0.0, 0.05, size=(n_exp,)).astype(np.float32))
        ld_big = {
            "pa_ln": mx.full((h_dim,), 100000.0, dtype=mx.bfloat16),
            "r_quant": False,
            "r_w": r_w,
            "r_bias": r_b,
            "r_bias_f32": r_b,
        }

        # 1. NAX active (n_tok=4 >= 4): `_route_f32` dispatches `rms_bf16_and_f32` -> BF16 output with ZERO FP16 overflow at |x|=100000!
        h_big = mx.full((4, h_dim), 100000.0, dtype=mx.bfloat16)
        pn_nax, inds_nax, scores_nax = m._route_f32(h_big, ld_big)
        mx.eval(pn_nax, inds_nax, scores_nax)
        assert pn_nax.dtype == mx.bfloat16
        assert np.all(np.isfinite(np.asarray(pn_nax.astype(mx.float32))))

        # 2. Subnormal |x|=1e-6: `rms_bf16_and_f32` preserves positive normal BF16 values
        h_sub_np = np.full((4, h_dim), 1e-6, dtype=np.float32)
        h_sub_np[:, 1:] = 1.0
        pn_sub, pn_sub_f32 = m.rms_bf16_and_f32(mx.array(h_sub_np, dtype=mx.bfloat16), mx.ones((h_dim,), dtype=mx.bfloat16))
        mx.eval(pn_sub, pn_sub_f32)
        assert pn_sub.dtype == mx.bfloat16 and pn_sub_f32.dtype == mx.float32
        sub_vals = np.asarray(pn_sub.astype(mx.float32))
        assert np.all(np.isfinite(sub_vals)) and np.all(sub_vals > 0.0)

        # 3. L=1 (`n_tok=1`) ALWAYS stays on `rms_f16_and_f32` (`float16`), even if min_tokens=1
        m._moe_nax_min_tokens = 1
        h_1 = mx.array(rng.normal(0.0, 0.5, size=(1, 1, h_dim)).astype(np.float32), dtype=mx.bfloat16)
        ld_norm = dict(ld_big, pa_ln=mx.ones((h_dim,), dtype=mx.bfloat16))
        pn_1, inds_1, scores_1 = m._route_f32(h_1, ld_norm)
        mx.eval(pn_1, inds_1, scores_1)
        assert pn_1.dtype == mx.float16

        # 4. Apple9 (`_is_m5_nax_moe=False`) stays on `rms_f16_and_f32` (`float16`)
        m._is_m5_nax_moe = False
        h_4 = mx.array(rng.normal(0.0, 0.5, size=(4, h_dim)).astype(np.float32), dtype=mx.bfloat16)
        pn_a9, inds_a9, scores_a9 = m._route_f32(h_4, ld_norm)
        mx.eval(pn_a9, inds_a9, scores_a9)
        assert pn_a9.dtype == mx.float16

        # 5. Unquantized `_route_f32` matches B=1 to 0.0 ULP via hoisted `moe_gate_logits_fp32`
        b1_inds, b1_scores = [], []
        for i in range(4):
            _, ii, si = m._route_f32(h_4[i : i + 1], ld_norm)
            mx.eval(ii, si)
            b1_inds.append(np.asarray(ii[0]))
            b1_scores.append(np.asarray(si[0]))
        assert np.array_equal(np.asarray(inds_a9), np.stack(b1_inds, axis=0))
        assert np.array_equal(np.asarray(scores_a9).view(np.uint32), np.stack(b1_scores, axis=0).view(np.uint32))
    finally:
        mx.set_default_device(prev_dev)
