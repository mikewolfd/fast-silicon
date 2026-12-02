"""Pure CPU parity, shape-invariance, and mutation-safety tests for OCR-6 `FastQwen35VisionModel` acceleration."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.qwen35_vision import (
    FastQwen35VisionModel,
    Qwen35VisionConfig,
    VisionPatchEmbed,
    _apply_vision_rope_qk,
    _rotate_half,
)


def _cosine_sim(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    denom = float((mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf))).item())
    if denom <= 0.0:
        return 1.0 if float(mx.max(mx.abs(af - bf)).item()) == 0.0 else 0.0
    return float((mx.sum(af * bf) / denom).item())


def _reference_conv3d_patch_embed(pe_mod: VisionPatchEmbed, pixel_values: mx.array) -> mx.array:
    x = pixel_values.reshape(
        -1,
        pe_mod.in_channels,
        pe_mod.temporal_patch_size,
        pe_mod.patch_size,
        pe_mod.patch_size,
    ).moveaxis(1, 4)
    return pe_mod.proj(x).reshape(-1, pe_mod.hidden_size)


def _reference_vit_forward(
    vis: FastQwen35VisionModel,
    pixel_values: mx.array,
    grid_thw: list[tuple[int, int, int]],
) -> mx.array:
    """Eager uncompiled reference matching the pre-OCR-6 `FastQwen35VisionModel` forward math."""
    dtype = vis.patch_embed.proj.weight.dtype
    geom = vis._get_grid_geometry(grid_thw, dtype)
    x = _reference_conv3d_patch_embed(vis.patch_embed, pixel_values.astype(dtype))

    # Reference bilinear pos_embed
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
    n_frames = len(cu_seqlens) - 1

    for blk in vis.blocks:
        h1 = blk.norm1(x)
        seq_len = int(h1.shape[0])
        nh = blk.attn.num_heads
        hd = blk.attn.head_dim
        qkv = blk.attn.qkv(h1).reshape(seq_len, 3, nh, hd).transpose(1, 0, 2, 3)
        qf = qkv[0][None, ...].astype(mx.float32)
        kf = qkv[1][None, ...].astype(mx.float32)
        cf = rope_cos.astype(mx.float32)
        sf = rope_sin.astype(mx.float32)
        q = ((qf * cf) + (_rotate_half(qf) * sf)).astype(h1.dtype)
        k = ((kf * cf) + (_rotate_half(kf) * sf)).astype(h1.dtype)
        v = qkv[2]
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


def _make_cfg(*, depth: int = 4, hidden_size: int = 32, num_heads: int = 4) -> Qwen35VisionConfig:
    return Qwen35VisionConfig(
        depth=depth,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_heads=num_heads,
        in_channels=3,
        patch_size=4,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=64,
        out_hidden_size=48,
    )


def _scale_weights(vis: FastQwen35VisionModel, scale: float = 0.08) -> None:
    """Keep random test weights in realistic Transformer scale so 12L BF16 activations stay well-conditioned."""
    def _walk(obj: object) -> object:
        if isinstance(obj, mx.array):
            return obj * scale
        if isinstance(obj, dict):
            return {k: (_walk(v) if k != "weight" or (isinstance(v, mx.array) and v.ndim >= 2) else v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk(v) for v in obj]
        return obj

    scaled = _walk(vis.parameters())
    vis.update(scaled)  # type: ignore[arg-type]


def test_patch_embed_2d_gemm_matches_conv3d_and_invalidates_cache_cpu() -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(11)
        cfg = _make_cfg(depth=1, hidden_size=32, num_heads=4)
        pe = VisionPatchEmbed(cfg)
        mx.eval(pe.parameters())
        patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size

        # Derived 2D cache must never pollute nn.Module parameter/state trees.
        assert "_w2d_cache" not in pe.parameters()
        assert "_w2d_cache" not in pe.trainable_parameters()
        assert "_w2d_cache" not in pe.state

        px_f32 = mx.random.normal((24, patch_dim), dtype=mx.float32)
        out_2d = pe(px_f32)
        ref_3d = _reference_conv3d_patch_embed(pe, px_f32)
        mx.eval(out_2d, ref_3d)
        assert float(mx.max(mx.abs(out_2d - ref_3d)).item()) < 1e-5
        assert pe._w2d_cache.weight_2d is not None
        assert "_w2d_cache" not in pe.parameters()

        # Casting via set_dtype must invalidate and rebuild the 2D weight cache cleanly.
        pe.set_dtype(mx.bfloat16)
        mx.eval(pe.parameters())
        px_bf = px_f32.astype(mx.bfloat16)
        out_bf = pe(px_bf)
        ref_bf = _reference_conv3d_patch_embed(pe, px_bf)
        mx.eval(out_bf, ref_bf)
        assert out_bf.dtype == mx.bfloat16
        assert pe._w2d_cache.src_dtype == mx.bfloat16
        assert _cosine_sim(out_bf, ref_bf) >= 0.99999

        # Direct weight replacement (as in load_weights) must invalidate the cached view.
        new_w = (mx.random.normal(pe.proj.weight.shape) * 0.1).astype(mx.bfloat16)
        pe.proj.weight = new_w
        mx.eval(pe.parameters())
        out_reloaded = pe(px_bf)
        ref_reloaded = _reference_conv3d_patch_embed(pe, px_bf)
        mx.eval(out_reloaded, ref_reloaded)
        assert pe._w2d_cache.src_weight is new_w
        assert _cosine_sim(out_reloaded, ref_reloaded) >= 0.99999
    finally:
        mx.set_default_device(prev_dev)


def test_public_rope_and_rot_cos_sin_contracts_preserved_cpu() -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(23)
        for dtype in (mx.float32, mx.bfloat16):
            for seq_len in (16, 24, 36, 12):
                q = mx.random.normal((1, seq_len, 4, 16)).astype(dtype)
                k = mx.random.normal((1, seq_len, 4, 16)).astype(dtype)
                # Intentionally non-duplicated cos/sin halves to verify general public-helper parity.
                ang = mx.random.normal((1, seq_len, 1, 16), dtype=mx.float32)
                cos = mx.cos(ang)
                sin = mx.sin(ang)

                qo, ko = _apply_vision_rope_qk(q, k, cos, sin)
                qf = q.astype(mx.float32)
                kf = k.astype(mx.float32)
                q_ref = ((qf * cos) + (_rotate_half(qf) * sin)).astype(dtype)
                k_ref = ((kf * cos) + (_rotate_half(kf) * sin)).astype(dtype)
                mx.eval(qo, ko, q_ref, k_ref)

                assert qo.dtype == dtype and ko.dtype == dtype
                tol = 1e-5 if dtype == mx.float32 else 1e-2
                assert float(mx.max(mx.abs(qo.astype(mx.float32) - q_ref.astype(mx.float32))).item()) <= tol
                assert float(mx.max(mx.abs(ko.astype(mx.float32) - k_ref.astype(mx.float32))).item()) <= tol

        vis = FastQwen35VisionModel(_make_cfg(depth=1, hidden_size=64, num_heads=4))
        cos_t, sin_t = vis._rot_cos_sin([(1, 6, 8)])
        assert cos_t.shape == (1, 48, 1, 16)
        assert sin_t.shape == (1, 48, 1, 16)
    finally:
        mx.set_default_device(prev_dev)


def test_full_model_parity_across_multiple_shapes_and_groupings_cpu() -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. OvisOCR-like 12-layer hd=64 (scaled down to 2 heads -> dim=128) in BF16 across 4 distinct shapes
        mx.random.seed(101)
        cfg_12l = _make_cfg(depth=12, hidden_size=128, num_heads=2)
        vis_bf16 = FastQwen35VisionModel(cfg_12l)
        _scale_weights(vis_bf16, scale=0.05)
        vis_bf16.set_dtype(mx.bfloat16)
        mx.eval(vis_bf16.parameters())
        patch_dim = cfg_12l.in_channels * cfg_12l.temporal_patch_size * cfg_12l.patch_size * cfg_12l.patch_size

        for grid in [(1, 6, 8), (1, 8, 8), (1, 10, 12), (1, 4, 6)]:
            n_p = grid[0] * grid[1] * grid[2]
            px = mx.random.normal((n_p, patch_dim), dtype=mx.float32)
            out = vis_bf16(px, [grid])
            ref = _reference_vit_forward(vis_bf16, px, [grid])
            mx.eval(out, ref)
            assert out.shape == (n_p // 4, cfg_12l.out_hidden_size)
            assert not bool(mx.any(mx.isnan(out)).item())
            assert not bool(mx.any(mx.isinf(out)).item())
            assert _cosine_sim(out, ref) >= 0.9998

        # 2. Uniform, repeated-length heterogeneous (Lever C), all-distinct heterogeneous, and t>1 grids
        mx.random.seed(202)
        cfg_nu = _make_cfg(depth=4, hidden_size=144, num_heads=2)  # hd=72 (NuExtract-like)
        vis = FastQwen35VisionModel(cfg_nu)
        _scale_weights(vis, scale=0.06)
        vis.set_dtype(mx.bfloat16)
        mx.eval(vis.parameters())

        p_a = mx.random.normal((64, patch_dim), dtype=mx.float32)  # (1, 8, 8)
        p_b = mx.random.normal((48, patch_dim), dtype=mx.float32)  # (1, 6, 8)
        p_c = mx.random.normal((64, patch_dim), dtype=mx.float32)  # (1, 8, 8)
        p_d = mx.random.normal((48, patch_dim), dtype=mx.float32)  # (1, 6, 8)
        p_e = mx.random.normal((24, patch_dim), dtype=mx.float32)  # (1, 4, 6)

        # Uniform multi-frame
        out_unif = vis(mx.concatenate([p_a, p_c], axis=0), [(1, 8, 8), (1, 8, 8)])
        ref_unif = _reference_vit_forward(vis, mx.concatenate([p_a, p_c], axis=0), [(1, 8, 8), (1, 8, 8)])
        mx.eval(out_unif, ref_unif)
        assert _cosine_sim(out_unif, ref_unif) >= 0.9998

        # Heterogeneous with repeated lengths (exercises Lever C length_groups batching)
        mixed_grids = [(1, 8, 8), (1, 6, 8), (1, 8, 8), (1, 6, 8)]
        geom_mixed = vis._get_grid_geometry(mixed_grids, mx.bfloat16)
        assert geom_mixed.uniform_frame_len == 0
        assert dict(geom_mixed.length_groups) == {64: (0, 2), 48: (1, 3)}
        px_mixed = mx.concatenate([p_a, p_b, p_c, p_d], axis=0)
        out_mixed = vis(px_mixed, mixed_grids)
        ref_mixed = _reference_vit_forward(vis, px_mixed, mixed_grids)
        mx.eval(out_mixed, ref_mixed)
        assert out_mixed.shape == ref_mixed.shape
        assert _cosine_sim(out_mixed, ref_mixed) >= 0.9998

        # Heterogeneous all-distinct lengths
        dist_grids = [(1, 8, 8), (1, 6, 8), (1, 4, 6)]
        geom_dist = vis._get_grid_geometry(dist_grids, mx.bfloat16)
        assert geom_dist.length_groups == ()
        px_dist = mx.concatenate([p_a, p_b, p_e], axis=0)
        out_dist = vis(px_dist, dist_grids)
        ref_dist = _reference_vit_forward(vis, px_dist, dist_grids)
        mx.eval(out_dist, ref_dist)
        assert _cosine_sim(out_dist, ref_dist) >= 0.9998

        # Temporal t=2 single-item grid
        px_t2 = mx.random.normal((48, patch_dim), dtype=mx.float32)
        out_t2 = vis(px_t2, [(2, 4, 6)])
        ref_t2 = _reference_vit_forward(vis, px_t2, [(2, 4, 6)])
        mx.eval(out_t2, ref_t2)
        assert out_t2.shape == (12, cfg_nu.out_hidden_size)
        assert _cosine_sim(out_t2, ref_t2) >= 0.9998
    finally:
        mx.set_default_device(prev_dev)


def test_quantized_and_set_dtype_mutation_safety_cpu() -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(303)
        cfg = _make_cfg(depth=2, hidden_size=64, num_heads=4)
        vis = FastQwen35VisionModel(cfg)
        _scale_weights(vis, scale=0.06)
        mx.eval(vis.parameters())
        patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size

        px = mx.random.normal((48, patch_dim), dtype=mx.float32)
        out_f32 = vis(px, [(1, 6, 8)])
        mx.eval(out_f32)
        assert out_f32.dtype == mx.float32

        # Cast live model weights to BF16 and verify compiled paths reflect new weights/dtype cleanly.
        vis.set_dtype(mx.bfloat16)
        mx.eval(vis.parameters())
        out_bf16 = vis(px, [(1, 6, 8)])
        ref_bf16 = _reference_vit_forward(vis, px, [(1, 6, 8)])
        mx.eval(out_bf16, ref_bf16)
        assert out_bf16.dtype == mx.bfloat16
        assert _cosine_sim(out_bf16, ref_bf16) >= 0.9998

        # Quantize nn.Linear layers to verify safe fallback out of dense compiled helpers across 3 shapes.
        nn.quantize(
            vis,
            group_size=32,
            bits=8,
            class_predicate=lambda _, mod: isinstance(mod, nn.Linear),
        )
        mx.eval(vis.parameters())
        for grid in [(1, 6, 8), (1, 8, 8), (1, 4, 6)]:
            n_p = grid[0] * grid[1] * grid[2]
            px_q = mx.random.normal((n_p, patch_dim), dtype=mx.float32)
            out_q = vis(px_q, [grid])
            mx.eval(out_q)
            assert out_q.shape == (n_p // 4, cfg.out_hidden_size)
            assert not bool(mx.any(mx.isnan(out_q)).item())
            assert not bool(mx.any(mx.isinf(out_q)).item())
    finally:
        mx.set_default_device(prev_dev)


def test_direct_legacy_block_and_attention_signatures_and_lazy_pil_cpu(monkeypatch) -> None:
    import fast_shared.qwen35_vision as qv

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(404)
        cfg = _make_cfg(depth=1, hidden_size=32, num_heads=4)
        vis = FastQwen35VisionModel(cfg)
        mx.eval(vis.parameters())
        blk = vis.blocks[0]

        # Call VisionBlock and VisionAttention with legacy kwargs only (no rope_cos_half / length_groups).
        grids = [(1, 6, 8), (1, 4, 6), (1, 6, 8)]
        geom = vis._get_grid_geometry(grids, mx.float32)
        total_l = sum(t * h * w for t, h, w in grids)
        x = mx.random.normal((total_l, cfg.hidden_size), dtype=mx.float32)
        y_blk = blk(
            x,
            cu_seqlens=geom.cu_seqlens,
            rope_cos=geom.rope_cos,
            rope_sin=geom.rope_sin,
            uniform_frame_len=geom.uniform_frame_len,
        )
        y_attn = blk.attn(
            x,
            cu_seqlens=geom.cu_seqlens,
            rope_cos=geom.rope_cos,
            rope_sin=geom.rope_sin,
            uniform_frame_len=geom.uniform_frame_len,
        )
        mx.eval(y_blk, y_attn)
        assert y_blk.shape == x.shape and y_attn.shape == x.shape
        assert not bool(mx.any(mx.isnan(y_blk)).item())
        assert not bool(mx.any(mx.isnan(y_attn)).item())

        # Verify Apple10 NAX force_fused SDPA gate strictly requires GPU + Apple10 + hd=64 + bf16/fp16 + L>=4096.
        attn_64 = qv.VisionAttention(dim=128, num_heads=2)  # hd=64
        attn_72 = qv.VisionAttention(dim=144, num_heads=2)  # hd=72
        monkeypatch.setattr(qv, "_supports_apple10_vit_force_fused", lambda: True)
        # CPU device must always disable force_fused.
        assert attn_64._use_apple10_force_fused(8000, mx.bfloat16) is False
        monkeypatch.setattr(qv.mx, "default_device", lambda: mx.gpu)
        assert attn_64._use_apple10_force_fused(8000, mx.bfloat16) is True
        assert attn_64._use_apple10_force_fused(8000, mx.float16) is True
        assert attn_64._use_apple10_force_fused(8000, mx.float32) is False
        assert attn_64._use_apple10_force_fused(2400, mx.bfloat16) is False
        assert attn_72._use_apple10_force_fused(8000, mx.bfloat16) is False
        monkeypatch.setattr(qv, "_supports_apple10_vit_force_fused", lambda: False)
        assert attn_64._use_apple10_force_fused(8000, mx.bfloat16) is False

        # Subprocess check: importing qwen35_vision must never eagerly import PIL.
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    f"import sys; sys.path.insert(0, {src_dir!r}); "
                    "import fast_shared.qwen35_vision; "
                    "assert 'PIL' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
    finally:
        mx.set_default_device(prev_dev)
