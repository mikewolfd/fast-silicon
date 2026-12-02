"""Isolated Base M5 op-level profiler and paired ABBA benchmark for OCR-6 `FastQwen35VisionModel`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import numpy as np

from fast_shared.qwen35_vision import (
    FastQwen35VisionModel,
    _apply_vision_rope_qk_halves,
    _rope_sdpa_halves,
    _rope_sdpa_halves_force_fused,
    _rotate_half,
)


@mx.compile
def _orig_apply_vision_rope_qk(
    q: mx.array,
    k: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> tuple[mx.array, mx.array]:
    orig_dtype = q.dtype
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    cf = cos.astype(mx.float32)
    sf = sin.astype(mx.float32)
    q_out = (qf * cf) + (_rotate_half(qf) * sf)
    k_out = (kf * cf) + (_rotate_half(kf) * sf)
    return q_out.astype(orig_dtype), k_out.astype(orig_dtype)


def _baseline_conv3d_patch_embed(vis: FastQwen35VisionModel, pixel_values: mx.array, dtype: mx.Dtype) -> mx.array:
    x_in = pixel_values.astype(dtype).reshape(
        -1,
        vis.patch_embed.in_channels,
        vis.patch_embed.temporal_patch_size,
        vis.patch_embed.patch_size,
        vis.patch_embed.patch_size,
    ).moveaxis(1, 4)
    return vis.patch_embed.proj(x_in).reshape(-1, vis.patch_embed.hidden_size)


def _baseline_forward(
    vis: FastQwen35VisionModel,
    pixel_values: mx.array,
    grid_thw: list[tuple[int, int, int]],
) -> mx.array:
    """Pre-OCR-6 baseline forward path on the exact same `FastQwen35VisionModel` weights."""
    dtype = vis.patch_embed.proj.weight.dtype
    geom = vis._get_grid_geometry(grid_thw, dtype)
    x = _baseline_conv3d_patch_embed(vis, pixel_values, dtype)

    ms = vis.spatial_merge_size
    pe = vis.pos_embed(geom.idx_mx) * geom.wgt_mx[:, :, None]
    patch_pe = pe[0] + pe[1] + pe[2] + pe[3]
    parts = mx.split(patch_pe, list(geom.split_offsets), axis=0) if geom.split_offsets else [patch_pe]
    permuted: list[mx.array] = []
    for part, (t, h, w) in zip(parts, grid_thw):
        t_i, h_i, w_i = int(t), int(h), int(w)
        dim = int(part.shape[-1])
        tiled = mx.tile(part, (t_i, 1)).reshape(t_i, h_i // ms, ms, w_i // ms, ms, dim)
        permuted.append(tiled.transpose(0, 1, 3, 2, 4, 5).reshape(-1, dim))
    x = x + mx.concatenate(permuted, axis=0)

    cu_seqlens = geom.cu_seqlens
    rope_cos = geom.rope_cos
    rope_sin = geom.rope_sin
    uniform_frame_len = geom.uniform_frame_len
    n_frames = len(cu_seqlens) - 1

    for blk in vis.blocks:
        h1 = blk.norm1(x)
        seq_len = int(h1.shape[0])
        nh = blk.attn.num_heads
        hd = blk.attn.head_dim
        qkv = blk.attn.qkv(h1).reshape(seq_len, 3, nh, hd).transpose(1, 0, 2, 3)
        q, k = _orig_apply_vision_rope_qk(qkv[0][None, ...], qkv[1][None, ...], rope_cos, rope_sin)
        v = qkv[2]
        if n_frames > 1 and uniform_frame_len > 0 and n_frames * uniform_frame_len == seq_len:
            qb = q[0].reshape(n_frames, uniform_frame_len, nh, hd).transpose(0, 2, 1, 3)
            kb = k[0].reshape(n_frames, uniform_frame_len, nh, hd).transpose(0, 2, 1, 3)
            vb = v.reshape(n_frames, uniform_frame_len, nh, hd).transpose(0, 2, 1, 3)
            attn_b = mx.fast.scaled_dot_product_attention(qb, kb, vb, scale=blk.attn.scale)
            out = attn_b.transpose(0, 2, 1, 3).reshape(seq_len, -1)
        else:
            qh = q[0].transpose(1, 0, 2)[None, ...]
            kh = k[0].transpose(1, 0, 2)[None, ...]
            vh = v.transpose(1, 0, 2)[None, ...]
            if n_frames <= 1:
                attn_out = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=blk.attn.scale)
            else:
                split_pts = cu_seqlens[1:-1]
                qs = mx.split(qh, split_pts, axis=2)
                ks = mx.split(kh, split_pts, axis=2)
                vs = mx.split(vh, split_pts, axis=2)
                attn_out = mx.concatenate(
                    [mx.fast.scaled_dot_product_attention(qi, ki, vi, scale=blk.attn.scale) for qi, ki, vi in zip(qs, ks, vs)],
                    axis=2,
                )
            out = attn_out[0].transpose(1, 0, 2).reshape(seq_len, -1)
        x = x + blk.attn.proj(out)
        h2 = blk.norm2(x)
        x = x + blk.mlp.linear_fc2(blk.mlp.act_fn(blk.mlp.linear_fc1(h2)))

    hm = vis.merger.norm(x).reshape(-1, vis.merger.merged_dim)
    return vis.merger.linear_fc2(vis.merger.act_fn(vis.merger.linear_fc1(hm)))


def _accel_blocks_from_conv3d(
    vis: FastQwen35VisionModel,
    pixel_values: mx.array,
    grid_thw: list[tuple[int, int, int]],
) -> mx.array:
    """Diagnostic variant using baseline Conv3d PatchEmbed + accelerated blocks/pos_embed."""
    dtype = vis.patch_embed.proj.weight.dtype
    geom = vis._get_grid_geometry(grid_thw, dtype)
    x = _baseline_conv3d_patch_embed(vis, pixel_values, dtype)
    x = x + vis._pos_embed_interpolate(grid_thw, geom=geom)
    for blk in vis.blocks:
        x = blk(
            x,
            cu_seqlens=geom.cu_seqlens,
            rope_cos=geom.rope_cos,
            rope_sin=geom.rope_sin,
            uniform_frame_len=geom.uniform_frame_len,
            rope_cos_half=geom.rope_cos_half,
            rope_sin_half=geom.rope_sin_half,
            length_groups=geom.length_groups,
        )
    return vis.merger(x)


def _cosine_sim(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    denom = float((mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf))).item())
    return float((mx.sum(af * bf) / max(denom, 1e-12)).item())


def _time_fn(fn, *, warmup: int = 2, iters: int = 5) -> dict[str, float]:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)  # guard: allow-eval
    mx.synchronize()
    mx.reset_peak_memory()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)  # guard: allow-eval
        mx.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = float(mx.get_peak_memory()) / float(1024 * 1024)
    times_ms.sort()
    return {
        "median_ms": round(times_ms[len(times_ms) // 2], 3),
        "mean_ms": round(sum(times_ms) / len(times_ms), 3),
        "min_ms": round(times_ms[0], 3),
        "peak_mlx_mb": round(peak_mb, 2),
    }


def _make_doc_pixels(grid: tuple[int, int, int]) -> mx.array:
    """Create deterministic document-like patch tensor in `[-1, 1]` (white paper + dark text/table stripes)."""
    _t, h_p, w_p = grid
    rng = np.random.default_rng(2026 + h_p * 31 + w_p)
    arr = np.ones((h_p * w_p, 3, 2, 16, 16), dtype=np.float32)
    # Dark horizontal rules & synthetic text ink on ~30% of patches
    n_tot = h_p * w_p
    ink_rows = rng.choice(n_tot, size=max(1, n_tot // 3), replace=False)
    for idx in ink_rows:
        arr[idx, :, :, 4:12, 2:14] = rng.uniform(-1.0, 0.2, size=(3, 1, 8, 12)).astype(np.float32)
    return mx.array(arr.reshape(n_tot, -1), dtype=mx.float32)


def _profile_ops(vis: FastQwen35VisionModel, grids: list[tuple[str, tuple[int, int, int]]], iters: int) -> list[dict[str, Any]]:
    dtype = vis.patch_embed.proj.weight.dtype
    patch_dim = vis.patch_embed._patch_dim
    depth = len(vis.blocks)
    dim = int(vis.cfg.hidden_size)
    nh = int(vis.cfg.num_heads)
    hd = dim // nh
    half = hd // 2
    scale = hd**-0.5
    results: list[dict[str, Any]] = []

    for label, grid in grids:
        n_p = grid[0] * grid[1] * grid[2]
        px = _make_doc_pixels(grid).astype(dtype)
        geom = vis._get_grid_geometry([grid], dtype)
        x_hid = vis.patch_embed(px) + vis._pos_embed_interpolate([grid], geom=geom)
        mx.eval(px, x_hid)  # guard: allow-eval

        def _pe_conv3d():
            return _baseline_conv3d_patch_embed(vis, px, dtype)

        def _pe_2d():
            return vis.patch_embed(px)

        def _qkv_12l():
            outs = [blk.attn.qkv(blk.norm1(x_hid)) for blk in vis.blocks]
            return outs

        qkv_sample = vis.blocks[0].attn.qkv(vis.blocks[0].norm1(x_hid))
        mx.eval(qkv_sample)  # guard: allow-eval
        qkv6 = qkv_sample.reshape(1, n_p, 3, nh, 2, half)
        q0 = qkv6[:, :, 0, :, 0, :].swapaxes(1, 2)
        q1 = qkv6[:, :, 0, :, 1, :].swapaxes(1, 2)
        k0 = qkv6[:, :, 1, :, 0, :].swapaxes(1, 2)
        k1 = qkv6[:, :, 1, :, 1, :].swapaxes(1, 2)
        v_strided = qkv_sample.reshape(1, n_p, 3, nh, hd)[:, :, 2, :, :].swapaxes(1, 2)
        v_contig = mx.contiguous(v_strided)
        ch = geom.rope_cos_half.reshape(1, n_p, 1, half).swapaxes(1, 2)
        sh = geom.rope_sin_half.reshape(1, n_p, 1, half).swapaxes(1, 2)
        qh, kh = _apply_vision_rope_qk_halves(q0, q1, k0, k1, ch, sh)
        qh_c = mx.contiguous(qh)
        kh_c = mx.contiguous(kh)
        mx.eval(qh_c, kh_c, v_strided, v_contig)  # guard: allow-eval

        def _sdpa_strided_12l():
            return [mx.fast.scaled_dot_product_attention(qh_c, kh_c, v_strided, scale=scale) for _ in range(depth)]

        def _sdpa_contig_12l():
            return [mx.fast.scaled_dot_product_attention(qh_c, kh_c, v_contig, scale=scale) for _ in range(depth)]

        def _sdpa_ff_12l():
            return [
                mx.fast.scaled_dot_product_attention(qh_c, kh_c, v_contig, scale=scale, force_fused=True)
                for _ in range(depth)
            ]

        def _rope_sdpa_12l():
            return [_rope_sdpa_halves(q0, q1, k0, k1, v_strided, ch, sh, scale) for _ in range(depth)]

        def _rope_sdpa_ff_12l():
            return [_rope_sdpa_halves_force_fused(q0, q1, k0, k1, v_strided, ch, sh, scale) for _ in range(depth)]

        def _mlp_12l():
            y = x_hid
            for blk in vis.blocks:
                y = y + blk.mlp(blk.norm2(y))
            return y

        def _fc1_gelu_12l():
            return [blk.mlp.act_fn(blk.mlp.linear_fc1(x_hid)) for blk in vis.blocks]

        t_pe_conv3d = _time_fn(_pe_conv3d, iters=iters)
        t_pe_2d = _time_fn(_pe_2d, iters=iters)
        t_qkv = _time_fn(_qkv_12l, iters=iters)
        t_sdpa_strided = _time_fn(_sdpa_strided_12l, iters=iters)
        t_sdpa_contig = _time_fn(_sdpa_contig_12l, iters=iters)
        try:
            t_sdpa_ff = _time_fn(_sdpa_ff_12l, iters=iters)
            t_rope_sdpa_ff = _time_fn(_rope_sdpa_ff_12l, iters=iters)
        except Exception as exc:
            t_sdpa_ff = {"error": str(exc)}
            t_rope_sdpa_ff = {"error": str(exc)}
        t_rope_sdpa = _time_fn(_rope_sdpa_12l, iters=iters)
        t_mlp = _time_fn(_mlp_12l, iters=iters)
        t_fc1_gelu = _time_fn(_fc1_gelu_12l, iters=iters)

        # PatchEmbed parity alone
        pe_c3d = _pe_conv3d()
        pe_2d = _pe_2d()
        mx.eval(pe_c3d, pe_2d)  # guard: allow-eval

        sdpa_flops = depth * 4.0 * nh * float(n_p) * float(n_p) * float(hd)
        sdpa_tf = sdpa_flops / (t_sdpa_contig["median_ms"] * 1e-3) / 1e12 if t_sdpa_contig["median_ms"] > 0 else 0.0

        results.append(
            {
                "label": label,
                "grid_thw": list(grid),
                "n_patches": n_p,
                "patch_embed_conv3d_ms": t_pe_conv3d["median_ms"],
                "patch_embed_2d_ms": t_pe_2d["median_ms"],
                "patch_embed_cos": round(_cosine_sim(pe_2d, pe_c3d), 8),
                "patch_embed_max_abs": round(
                    float(mx.max(mx.abs(pe_2d.astype(mx.float32) - pe_c3d.astype(mx.float32))).item()), 6
                ),
                "norm1_qkv_12l_ms": t_qkv["median_ms"],
                "sdpa_strided_12l_ms": t_sdpa_strided["median_ms"],
                "sdpa_contig_12l_ms": t_sdpa_contig["median_ms"],
                "sdpa_contig_tflops": round(sdpa_tf, 2),
                "sdpa_force_fused_12l": t_sdpa_ff,
                "rope_sdpa_12l_ms": t_rope_sdpa["median_ms"],
                "rope_sdpa_ff_12l": t_rope_sdpa_ff,
                "mlp_12l_ms": t_mlp["median_ms"],
                "fc1_gelu_12l_ms": t_fc1_gelu["median_ms"],
            }
        )
        mx.clear_cache()
    return results


def _run_abba(
    vis: FastQwen35VisionModel,
    cases: list[tuple[str, list[tuple[int, int, int]], str]],
    iters: int,
) -> list[dict[str, Any]]:
    patch_dim = vis.patch_embed._patch_dim
    rows: list[dict[str, Any]] = []
    for label, grids, kind in cases:
        n_p = sum(t * h * w for t, h, w in grids)
        if kind == "doc":
            px = mx.concatenate([_make_doc_pixels(g) for g in grids], axis=0)
        else:
            mx.random.seed(5678 + n_p)
            px = mx.random.normal((n_p, patch_dim), dtype=mx.float32)
        mx.eval(px)  # guard: allow-eval

        # Parity checks: full accel vs baseline AND blocks-only (same Conv3d input) vs baseline
        out_base = _baseline_forward(vis, px, grids)
        out_acc = vis(px, grids)
        out_blk = _accel_blocks_from_conv3d(vis, px, grids)
        mx.eval(out_base, out_acc, out_blk)  # guard: allow-eval
        cos_full = _cosine_sim(out_acc, out_base)
        max_abs_full = float(mx.max(mx.abs(out_acc.astype(mx.float32) - out_base.astype(mx.float32))).item())
        cos_blk = _cosine_sim(out_blk, out_base)
        max_abs_blk = float(mx.max(mx.abs(out_blk.astype(mx.float32) - out_base.astype(mx.float32))).item())
        nan_count = int(mx.sum(mx.isnan(out_acc)).item())

        # Paired ABBA: A1 -> B1 -> B2 -> A2
        a1 = _time_fn(lambda: _baseline_forward(vis, px, grids), warmup=1, iters=iters)
        b1 = _time_fn(lambda: vis(px, grids), warmup=1, iters=iters)
        b2 = _time_fn(lambda: vis(px, grids), warmup=1, iters=iters)
        a2 = _time_fn(lambda: _baseline_forward(vis, px, grids), warmup=1, iters=iters)

        base_ms = 0.5 * (a1["median_ms"] + a2["median_ms"])
        acc_ms = 0.5 * (b1["median_ms"] + b2["median_ms"])
        base_peak = max(a1["peak_mlx_mb"], a2["peak_mlx_mb"])
        acc_peak = max(b1["peak_mlx_mb"], b2["peak_mlx_mb"])
        speedup = base_ms / acc_ms if acc_ms > 0 else 0.0
        ram_delta_pct = ((acc_peak - base_peak) / base_peak * 100.0) if base_peak > 0 else 0.0

        rows.append(
            {
                "label": label,
                "kind": kind,
                "grids": [list(g) for g in grids],
                "n_patches": n_p,
                "baseline_ms": round(base_ms, 3),
                "accel_ms": round(acc_ms, 3),
                "speedup": round(speedup, 4),
                "cos": round(cos_full, 7),
                "max_abs": round(max_abs_full, 6),
                "blocks_only_cos": round(cos_blk, 7),
                "blocks_only_max_abs": round(max_abs_blk, 6),
                "nan_count": nan_count,
                "baseline_peak_mb": round(base_peak, 2),
                "accel_peak_mb": round(acc_peak, 2),
                "peak_delta_pct": round(ram_delta_pct, 2),
            }
        )
        mx.clear_cache()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Profile and ABBA-benchmark FastQwen35VisionModel (OCR-6).")
    ap.add_argument("--model-dir", type=str, default="", help="Path to OvisOCR2/3 checkpoint directory (auto-resolved if omitted).")
    ap.add_argument("--iters", type=int, default=5, help="Timed iterations per arm.")
    ap.add_argument("--profile-ops", action="store_true", help="Run per-op Base M5 breakdown.")
    ap.add_argument("--out", type=str, default="", help="Optional JSON output path.")
    args = ap.parse_args()

    if args.model_dir:
        mdir = Path(args.model_dir).expanduser().resolve()
    else:
        from fast_ocr.paths import resolve_ocr_model_dir

        mdir = resolve_ocr_model_dir()

    vis = FastQwen35VisionModel.from_pretrained(mdir, dtype=mx.bfloat16)
    mx.eval(vis.parameters())  # guard: allow-eval

    abba_cases: list[tuple[str, list[tuple[int, int, int]], str]] = [
        ("fintab_compact_1200", [(1, 30, 40)], "doc"),
        ("fintab_med_2400", [(1, 40, 60)], "doc"),
        ("omnidoc_med_8000", [(1, 100, 80)], "doc"),
        ("page_a_14400", [(1, 120, 120)], "doc"),
        ("page_c_26112", [(1, 136, 192)], "doc"),
        ("hetero_repeat_4x", [(1, 30, 40), (1, 40, 60), (1, 30, 40), (1, 40, 60)], "doc"),
        ("randn_2400_check", [(1, 40, 60)], "randn"),
    ]
    abba_rows = _run_abba(vis, abba_cases, iters=max(1, int(args.iters)))

    # Multi-shape cold-sequence ABBA (10 distinct FinTabNet-like shapes, measuring recompile thrash elimination)
    distinct_grids = [(1, 24 + 2 * i, 36 + 2 * (i % 5)) for i in range(10)]
    distinct_px = [_make_doc_pixels(g) for g in distinct_grids]
    mx.eval(*distinct_px)  # guard: allow-eval

    def _seq_base():
        outs = [_baseline_forward(vis, px, [g]) for px, g in zip(distinct_px, distinct_grids)]
        mx.eval(*outs)  # guard: allow-eval
        return outs[-1]

    def _seq_acc():
        outs = [vis(px, [g]) for px, g in zip(distinct_px, distinct_grids)]
        mx.eval(*outs)  # guard: allow-eval
        return outs[-1]

    t_seq_base = _time_fn(_seq_base, warmup=0, iters=2)
    t_seq_acc = _time_fn(_seq_acc, warmup=0, iters=2)

    payload: dict[str, Any] = {
        "model_dir": str(mdir.name),
        "mlx_version": str(mx.__version__),
        "device_info": {k: str(v) for k, v in mx.device_info().items()},
        "abba": abba_rows,
        "distinct_10_shapes": {
            "baseline_ms": t_seq_base["median_ms"],
            "accel_ms": t_seq_acc["median_ms"],
            "speedup": round(t_seq_base["median_ms"] / max(t_seq_acc["median_ms"], 1e-6), 4),
        },
    }

    if args.profile_ops:
        op_grids = [
            ("fintab_1200", (1, 30, 40)),
            ("fintab_2400", (1, 40, 60)),
            ("omnidoc_8000", (1, 100, 80)),
            ("page_a_14400", (1, 120, 120)),
            ("page_c_26112", (1, 136, 192)),
        ]
        payload["op_profile"] = _profile_ops(vis, op_grids, iters=max(1, int(args.iters)))

    text = json.dumps(payload, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
