"""Pure-CPU dispatch, backbone wiring, and parity tests for Chunkwise WY GDN in kev_mlx.py."""
from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.gdn_kernels as gk
from fast_decision_models.kev_mlx import _build_qwen35_backbone, _run_kev_gdn_recurrence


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


def test_kev_backbone_set_gdn_chunkwise_wy_and_validation_cpu() -> None:
    """Verify _build_qwen35_backbone accepts gdn_chunkwise_wy and set_gdn_chunkwise_wy updates linear layers."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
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
            return mx.array((rng.standard_normal(shape) * 0.02).astype(np.float32)).astype(mx.bfloat16)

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

        backbone = _build_qwen35_backbone(text_cfg, weights, gdn_chunkwise_wy="auto")
        assert backbone.layers[0].is_linear and backbone.layers[0].linear_attn.gdn_chunkwise_wy == "auto"
        backbone.set_gdn_chunkwise_wy("on")
        assert backbone.layers[0].linear_attn.gdn_chunkwise_wy == "on"
        backbone.set_gdn_chunkwise_wy("off")
        assert backbone.layers[0].linear_attn.gdn_chunkwise_wy == "off"

        with pytest.raises(ValueError, match="chunkwise_wy"):
            backbone.set_gdn_chunkwise_wy("bogus")
        with pytest.raises(ValueError, match="chunkwise_wy"):
            _build_qwen35_backbone(text_cfg, weights, gdn_chunkwise_wy="bogus")
    finally:
        mx.set_default_device(prev)
