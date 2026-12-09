"""CPU unit tests for `fs-doqd`: Apple10 (M5 NAX) SWA D=256 `force_fused=True` SDPA gating in `FastGemma4Model`."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import pytest

from fast_gemma4.model import FastGemma4Model, should_force_fused_sdpa


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Apple10 SWA D=256 prefill (L >= 128) in BF16 and FP16 -> True
        (dict(is_apple10=True, is_full=False, head_dim=256, seq_l=128, dtype=mx.bfloat16, macos_version=(26, 2)), True),
        (dict(is_apple10=True, is_full=False, head_dim=256, seq_l=256, dtype=mx.bfloat16, macos_version=(27, 2)), True),
        (dict(is_apple10=True, is_full=False, head_dim=256, seq_l=4096, dtype=mx.float16, macos_version=(27, 2)), True),
        # Apple9 (M4 Pro) safety exclusion -> ALWAYS False
        (dict(is_apple10=False, is_full=False, head_dim=256, seq_l=256, dtype=mx.bfloat16, macos_version=(27, 2)), False),
        (dict(is_apple10=False, is_full=False, head_dim=256, seq_l=2048, dtype=mx.float16, macos_version=(27, 2)), False),
        # Global / full-attention D=512 exclusion -> False
        (dict(is_apple10=True, is_full=True, head_dim=256, seq_l=256, dtype=mx.bfloat16, macos_version=(27, 2)), False),
        (dict(is_apple10=True, is_full=True, head_dim=512, seq_l=256, dtype=mx.bfloat16, macos_version=(27, 2)), False),
        (dict(is_apple10=True, is_full=False, head_dim=512, seq_l=256, dtype=mx.bfloat16, macos_version=(27, 2)), False),
        (dict(is_apple10=True, is_full=False, head_dim=128, seq_l=256, dtype=mx.bfloat16, macos_version=(27, 2)), False),
        # Decode / short query exclusion (L_q < 128) -> False
        (dict(is_apple10=True, is_full=False, head_dim=256, seq_l=1, dtype=mx.bfloat16, macos_version=(27, 2)), False),
        (dict(is_apple10=True, is_full=False, head_dim=256, seq_l=64, dtype=mx.bfloat16, macos_version=(27, 2)), False),
        (dict(is_apple10=True, is_full=False, head_dim=256, seq_l=127, dtype=mx.bfloat16, macos_version=(27, 2)), False),
        # Unsupported dtype / OS / MLX probe -> False
        (dict(is_apple10=True, is_full=False, head_dim=256, seq_l=256, dtype=mx.float32, macos_version=(27, 2)), False),
        (dict(is_apple10=True, is_full=False, head_dim=256, seq_l=256, dtype=mx.bfloat16, macos_version=(26, 1)), False),
        (
            dict(
                is_apple10=True,
                is_full=False,
                head_dim=256,
                seq_l=256,
                dtype=mx.bfloat16,
                macos_version=(27, 2),
                sdpa_supports_force_fused=False,
            ),
            False,
        ),
    ],
)
def test_should_force_fused_sdpa_boundaries(kwargs: dict[str, Any], expected: bool) -> None:
    assert should_force_fused_sdpa(**kwargs) is expected


def test_model_sdpa_helper_passes_force_fused_only_when_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[dict[str, Any]] = []

    def _fake_sdpa(q, k, v, *, scale=1.0, mask=None, **kwargs):
        recorded.append({"shape": tuple(int(x) for x in q.shape), "dtype": q.dtype, "kwargs": dict(kwargs)})
        return mx.zeros_like(q)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _fake_sdpa)

    m = object.__new__(FastGemma4Model)
    m._macos_version = (27, 2)

    q256 = mx.zeros((1, 2, 128, 256), dtype=mx.bfloat16)
    k256 = mx.zeros((1, 1, 128, 256), dtype=mx.bfloat16)
    v256 = mx.zeros((1, 1, 128, 256), dtype=mx.bfloat16)

    # Apple10 SWA D=256 L=128 -> force_fused=True
    m._apple10_swa_d256_force_fused = True
    m._sdpa(q256, k256, v256, mask="causal", is_full=False, head_dim=256)
    assert recorded[-1]["kwargs"] == {"force_fused": True}

    # Apple10 Full-attention -> force_fused omitted
    m._sdpa(q256, k256, v256, mask="causal", is_full=True, head_dim=256)
    assert recorded[-1]["kwargs"] == {}

    # Apple10 SWA D=256 L=64 (<128) -> force_fused omitted
    q64 = mx.zeros((1, 2, 64, 256), dtype=mx.bfloat16)
    m._sdpa(q64, k256[:, :, :64, :], v256[:, :, :64, :], mask="causal", is_full=False, head_dim=256)
    assert recorded[-1]["kwargs"] == {}

    # Apple9 (M4 Pro) SWA D=256 L=128 -> force_fused omitted (zero M4 Pro change)
    m._apple10_swa_d256_force_fused = False
    m._sdpa(q256, k256, v256, mask="causal", is_full=False, head_dim=256)
    assert recorded[-1]["kwargs"] == {}
