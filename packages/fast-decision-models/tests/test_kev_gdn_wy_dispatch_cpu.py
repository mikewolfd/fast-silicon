"""Pure-CPU dispatch, backbone wiring, and parity tests for Chunkwise WY GDN in kev_mlx.py."""
from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import fast_decision_models.kev_mlx as kev_mlx
import fast_shared.gdn_kernels as gk
from fast_decision_models.kev_mlx import _build_qwen35_backbone, _run_kev_gdn_recurrence
from fast_shared.gdn_kernels import gated_delta_update_fallback, gdn_chunkwise_wy_prefill


def test_kev_run_gdn_recurrence_wy_dispatch_and_guards_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _run_kev_gdn_recurrence honors auto fail-closed, env/kwarg opt-in, and future Apple10 auto hook."""
    monkeypatch.delenv("FAST_SILICON_GDN_CHUNKWISE_WY", raising=False)
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)

    wy_calls: list[tuple[int, int, str]] = []
    native_calls: list[int] = []

    def _spy_wy(q, k, v, g, beta, state=None, *, state_mode="fp32", use_kernel=True):
        wy_calls.append((int(q.shape[0]), int(q.shape[1]), str(state_mode)))
        b_s, t_l = int(q.shape[0]), int(q.shape[1])
        hv, dv, dk = int(v.shape[2]), int(v.shape[3]), int(q.shape[3])
        return mx.zeros((b_s, t_l, hv, dv), dtype=q.dtype), mx.zeros((b_s, hv, dv, dk), dtype=mx.float32)

    def _spy_native(q, k, v, g, beta, init_st=None):
        native_calls.append(int(q.shape[1]))
        b_s, t_l = int(q.shape[0]), int(q.shape[1])
        hv, dv, dk = int(v.shape[2]), int(v.shape[3]), int(q.shape[3])
        return mx.zeros((b_s, t_l, hv, dv), dtype=q.dtype), mx.zeros((b_s, hv, dv, dk), dtype=mx.float32)

    monkeypatch.setattr(gk, "gdn_chunkwise_wy_prefill", _spy_wy)

    fake_gpu_mx = SimpleNamespace(
        DeviceType=mx.DeviceType,
        metal=SimpleNamespace(is_available=lambda: True),
        default_device=lambda: SimpleNamespace(type=mx.DeviceType.gpu),
        fast=SimpleNamespace(gated_delta_update=_spy_native),
    )

    q = mx.zeros((2, 128, 2, 128), dtype=mx.bfloat16)
    k = mx.zeros((2, 128, 2, 128), dtype=mx.bfloat16)
    v = mx.zeros((2, 128, 4, 128), dtype=mx.bfloat16)
    g = mx.ones((2, 128, 4), dtype=mx.float32)  # guard: allow-fp32
    beta = mx.zeros((2, 128, 4), dtype=mx.bfloat16)

    # 1. Default auto stays fail-closed -> mx.fast.gated_delta_update
    _run_kev_gdn_recurrence(q, k, v, g, beta, None, mx_mod=fake_gpu_mx, chunkwise_wy="auto")
    assert wy_calls == [] and native_calls == [128]

    # 2. Explicit chunkwise_wy="on" routes to WY at T >= 128, stays native at T < 128
    _run_kev_gdn_recurrence(q, k, v, g, beta, None, mx_mod=fake_gpu_mx, chunkwise_wy="on")
    assert wy_calls == [(2, 128, "fp32")]
    _run_kev_gdn_recurrence(
        q[:, :64], k[:, :64], v[:, :64], g[:, :64], beta[:, :64], None, mx_mod=fake_gpu_mx, chunkwise_wy="on"
    )
    assert len(wy_calls) == 1 and native_calls == [128, 64]

    # 3. FAST_SILICON_GDN_WY=1 activates auto, chunkwise_wy="off" overrides env
    monkeypatch.setenv("FAST_SILICON_GDN_WY", "1")
    _run_kev_gdn_recurrence(q, k, v, g, beta, None, mx_mod=fake_gpu_mx, chunkwise_wy="auto")
    assert len(wy_calls) == 2
    _run_kev_gdn_recurrence(q, k, v, g, beta, None, mx_mod=fake_gpu_mx, chunkwise_wy="off")
    assert len(wy_calls) == 2
    monkeypatch.delenv("FAST_SILICON_GDN_WY", raising=False)

    # 4. Future Apple10 calibration via gdn_chunkwise_wy_should_auto unlocks auto automatically
    monkeypatch.setattr(gk, "gdn_chunkwise_wy_should_auto", lambda **kw: True)
    _run_kev_gdn_recurrence(q, k, v, g, beta, None, mx_mod=fake_gpu_mx, chunkwise_wy="auto")
    assert len(wy_calls) == 3

    # 5. CPU device stays on native even when chunkwise_wy="on"
    fake_cpu_mx = SimpleNamespace(
        DeviceType=mx.DeviceType,
        metal=SimpleNamespace(is_available=lambda: True),
        default_device=lambda: SimpleNamespace(type=mx.DeviceType.cpu),
        fast=SimpleNamespace(gated_delta_update=_spy_native),
    )
    _run_kev_gdn_recurrence(q, k, v, g, beta, None, mx_mod=fake_cpu_mx, chunkwise_wy="on")
    assert len(wy_calls) == 3

    # 6. Fail-fast validation on invalid chunkwise_wy even on CPU or T==0, plus cached module reuse
    with pytest.raises(ValueError, match="chunkwise_wy"):
        _run_kev_gdn_recurrence(q, k, v, g, beta, None, mx_mod=fake_cpu_mx, chunkwise_wy="bogus")
    with pytest.raises(ValueError, match="chunkwise_wy"):
        _run_kev_gdn_recurrence(q[:, :0], k[:, :0], v[:, :0], g[:, :0], beta[:, :0], None, mx_mod=fake_gpu_mx, chunkwise_wy="bogus")
    assert kev_mlx._get_gdn_kernels_mod() is gk


def _make_mini_kev_backbone(gdn_chunkwise_wy: bool | str = "auto"):
    hidden_size = 64
    inter_size = 128
    vocab_size = 32
    text_cfg = {
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab_size,
        "eos_token_id": 1,
        "full_attention_interval": 2,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "rope_parameters": {"rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25},
    }
    key_dim = 2 * 32
    val_dim = 4 * 32
    conv_dim = 2 * key_dim + val_dim
    rng = np.random.default_rng(7)

    def _w(shape):
        return mx.array((rng.standard_normal(shape) * 0.05).astype(np.float32)).astype(mx.bfloat16)

    weights: dict[str, mx.array] = {
        "model.embed_tokens.weight": _w((vocab_size, hidden_size)),
        "model.norm.weight": mx.ones((hidden_size,), dtype=mx.bfloat16),
    }
    for li in range(2):
        px = f"model.layers.{li}."
        weights[px + "input_layernorm.weight"] = mx.ones((hidden_size,), dtype=mx.bfloat16)
        weights[px + "post_attention_layernorm.weight"] = mx.ones((hidden_size,), dtype=mx.bfloat16)
        weights[px + "mlp.gate_proj.weight"] = _w((inter_size, hidden_size))
        weights[px + "mlp.up_proj.weight"] = _w((inter_size, hidden_size))
        weights[px + "mlp.down_proj.weight"] = _w((hidden_size, inter_size))
        if (li + 1) % 2 != 0:
            weights[px + "linear_attn.conv1d.weight"] = _w((conv_dim, 4, 1))
            weights[px + "linear_attn.in_proj_qkv.weight"] = _w((conv_dim, hidden_size))
            weights[px + "linear_attn.in_proj_z.weight"] = _w((val_dim, hidden_size))
            weights[px + "linear_attn.in_proj_b.weight"] = _w((4, hidden_size))
            weights[px + "linear_attn.in_proj_a.weight"] = _w((4, hidden_size))
            weights[px + "linear_attn.dt_bias"] = mx.ones((4,), dtype=mx.bfloat16)
            weights[px + "linear_attn.A_log"] = mx.zeros((4,), dtype=mx.bfloat16)
            weights[px + "linear_attn.norm.weight"] = mx.ones((32,), dtype=mx.float32)  # guard: allow-fp32
            weights[px + "linear_attn.out_proj.weight"] = _w((hidden_size, val_dim))
        else:
            weights[px + "self_attn.q_proj.weight"] = _w((2 * 32 * 2, hidden_size))
            weights[px + "self_attn.k_proj.weight"] = _w((2 * 32, hidden_size))
            weights[px + "self_attn.v_proj.weight"] = _w((2 * 32, hidden_size))
            weights[px + "self_attn.o_proj.weight"] = _w((2 * 32, hidden_size))
            weights[px + "self_attn.q_norm.weight"] = mx.ones((32,), dtype=mx.bfloat16)
            weights[px + "self_attn.k_norm.weight"] = mx.ones((32,), dtype=mx.bfloat16)
    return text_cfg, weights, _build_qwen35_backbone(text_cfg, weights, gdn_chunkwise_wy=gdn_chunkwise_wy)


def test_kev_backbone_set_gdn_chunkwise_wy_and_validation_cpu() -> None:
    """Verify _build_qwen35_backbone normalizes gdn_chunkwise_wy and set_gdn_chunkwise_wy updates linear layers."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        text_cfg, weights, backbone = _make_mini_kev_backbone(gdn_chunkwise_wy=" AUTO ")
        assert backbone.layers[0].is_linear and backbone.layers[0].linear_attn.gdn_chunkwise_wy == "auto"
        backbone.set_gdn_chunkwise_wy(" ON ")
        assert backbone.layers[0].linear_attn.gdn_chunkwise_wy == "on"
        backbone.set_gdn_chunkwise_wy(" OFF ")
        assert backbone.layers[0].linear_attn.gdn_chunkwise_wy == "off"

        with pytest.raises(ValueError, match="chunkwise_wy"):
            backbone.set_gdn_chunkwise_wy("bogus")
        with pytest.raises(ValueError, match="chunkwise_wy"):
            _build_qwen35_backbone(text_cfg, weights, gdn_chunkwise_wy="bogus")
    finally:
        mx.set_default_device(prev)


def test_kev_gdn_wy_left_pad_conv_state_and_non_identity_fanout_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Kev linear_attn WY parity vs gated_delta_update_fallback under left-padding with non-zero conv_state and B>1 non-identity fanout (T>=128)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        _, _, backbone = _make_mini_kev_backbone(gdn_chunkwise_wy="on")
        lin = backbone.layers[0].linear_attn
        conv_dim = lin.conv_dim
        rng = np.random.default_rng(2026)

        def _make_ref_vs_wy_calls(mode: str):
            def _run(q, k, v, g, beta, init_st, *, mx_mod, chunkwise_wy="auto"):
                if mode == "wy":
                    return gdn_chunkwise_wy_prefill(q, k, v, g, beta, init_st, state_mode="fp32", use_kernel=False)
                return gated_delta_update_fallback(q, k, v, g, beta, init_st, state_mode="fp32")

            return _run

        # 1. Left-padded valid_token_scale with non-zero prior conv_state + rec_state (B=2, T=128)
        b_sz, t_len = 2, 128
        x = mx.array((rng.standard_normal((b_sz, t_len, 64)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
        vscale_np = np.ones((b_sz, t_len, 1), dtype=np.float32)
        vscale_np[0, :12, 0] = 0.0  # left-padded 12 tokens
        vscale_np[1, :3, 0] = 0.0   # left-padded 3 tokens
        vscale = mx.array(vscale_np, dtype=mx.bfloat16)

        conv0 = mx.array((rng.standard_normal((b_sz, 3, conv_dim)) * 0.25).astype(np.float32)).astype(mx.bfloat16)
        rec0 = mx.array((rng.standard_normal((b_sz, 4, 32, 32)) * 0.2).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32

        cache_ref = backbone.make_cache()[0]
        cache_ref.conv_state = conv0
        cache_ref.rec_state = rec0
        cache_wy = backbone.make_cache()[0]
        cache_wy.conv_state = conv0
        cache_wy.rec_state = rec0

        monkeypatch.setattr(kev_mlx, "_run_kev_gdn_recurrence", _make_ref_vs_wy_calls("ref"))
        out_ref = lin(x, cache_ref, valid_token_scale=vscale, write_state=True)
        monkeypatch.setattr(kev_mlx, "_run_kev_gdn_recurrence", _make_ref_vs_wy_calls("wy"))
        out_wy = lin(x, cache_wy, valid_token_scale=vscale, write_state=True)
        mx.eval(out_ref, out_wy, cache_ref.rec_state, cache_wy.rec_state)

        y_diff = float(np.max(np.abs(np.asarray(out_wy.astype(mx.float32)) - np.asarray(out_ref.astype(mx.float32)))))  # guard: allow-fp32
        s_diff = float(np.max(np.abs(np.asarray(cache_wy.rec_state) - np.asarray(cache_ref.rec_state))))
        assert np.isfinite(np.asarray(out_wy.astype(mx.float32))).all()  # guard: allow-fp32
        assert y_diff <= 5e-4, f"left-pad y_diff={y_diff}"
        assert s_diff <= 2e-4, f"left-pad s_diff={s_diff}"

        # 2. B=3 > 1 non_identity_fanout (T=128 > 64) for BOTH broadcast (src_b=1) and indexed take (src_b=2)
        for src_b, owner_list in ((1, [0, 0, 0]), (2, [0, 1, 0])):
            x_f = mx.array((rng.standard_normal((3, 128, 64)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
            conv_f = mx.array((rng.standard_normal((src_b, 3, conv_dim)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
            rec_f = mx.array((rng.standard_normal((src_b, 4, 32, 32)) * 0.2).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
            owner_mx = mx.array(owner_list, dtype=mx.int32)

            cf_ref = backbone.make_cache()[0]
            cf_ref.conv_state = conv_f
            cf_ref.rec_state = rec_f
            cf_wy = backbone.make_cache()[0]
            cf_wy.conv_state = conv_f
            cf_wy.rec_state = rec_f

            monkeypatch.setattr(kev_mlx, "_run_kev_gdn_recurrence", _make_ref_vs_wy_calls("ref"))
            of_ref = lin(x_f, cf_ref, owner_idx=owner_mx, owner_is_identity=False, write_state=True)
            monkeypatch.setattr(kev_mlx, "_run_kev_gdn_recurrence", _make_ref_vs_wy_calls("wy"))
            of_wy = lin(x_f, cf_wy, owner_idx=owner_mx, owner_is_identity=False, write_state=True)
            mx.eval(of_ref, of_wy, cf_ref.rec_state, cf_wy.rec_state)

            fy_diff = float(np.max(np.abs(np.asarray(of_wy.astype(mx.float32)) - np.asarray(of_ref.astype(mx.float32)))))  # guard: allow-fp32
            fs_diff = float(np.max(np.abs(np.asarray(cf_wy.rec_state) - np.asarray(cf_ref.rec_state))))
            assert np.isfinite(np.asarray(of_wy.astype(mx.float32))).all()  # guard: allow-fp32
            assert fy_diff <= 5e-4, f"fanout(src_b={src_b}) y_diff={fy_diff}"
            assert fs_diff <= 2e-4, f"fanout(src_b={src_b}) s_diff={fs_diff}"
    finally:
        mx.set_default_device(prev)
