from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.metal_mpp_int8 import (
    PACKS_META_ONLY,
    pack_affine_weights_for_mpp_i8,
    quantize_activations_i8_k64,
    should_use_mpp_int8_linear,
    should_use_mpp_w4a8,
    should_use_mpp_w8a8,
)


def test_pack_affine_weights_meta_only_and_explicit_packed_cpu() -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert PACKS_META_ONLY is True
        rng = np.random.default_rng(17)
        for bits in (4, 8):
            w = mx.array(rng.normal(scale=0.05, size=(128, 192)).astype(np.float32), dtype=mx.bfloat16)
            wq, sq, bq = mx.quantize(w, group_size=64, bits=bits, mode="affine")
            mx.eval(wq, sq, bq)

            wp_def, wm_def = pack_affine_weights_for_mpp_i8(wq, sq, bq, bits=bits, group_size=64)
            mx.eval(wp_def, wm_def)
            assert int(wp_def.size) == 0
            assert wp_def.dtype == mx.uint32
            assert wm_def.shape == (192 // 64, 128)
            assert wm_def.dtype == mx.uint32

            wp_full, wm_full = pack_affine_weights_for_mpp_i8(
                wq, sq, bq, bits=bits, group_size=64, include_packed=True
            )
            mx.eval(wp_full, wm_full)
            assert int(wp_full.size) > 0
            assert wp_full.dtype == (mx.int8 if bits == 8 else mx.uint32)
            assert np.array_equal(np.asarray(wm_full), np.asarray(wm_def))

        with pytest.raises(ValueError, match="group_size=64"):
            pack_affine_weights_for_mpp_i8(
                mx.zeros((64, 16), dtype=mx.uint32),
                mx.ones((64, 2), dtype=mx.bfloat16),
                mx.zeros((64, 2), dtype=mx.bfloat16),
                bits=8,
                group_size=32,
            )
    finally:
        mx.set_default_device(prev_dev)


def test_quantize_activations_i8_k64_validation_cpu() -> None:
    with pytest.raises(ValueError, match="Expected 2D"):
        quantize_activations_i8_k64(mx.zeros((2, 4, 64), dtype=mx.bfloat16))
    with pytest.raises(ValueError, match="multiple of 64"):
        quantize_activations_i8_k64(mx.zeros((4, 96), dtype=mx.bfloat16))


def test_should_use_mpp_int8_gating_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FAST_SILICON_MPP_W8A8", raising=False)
    assert not should_use_mpp_int8_linear(512, 1536, 12288, bits=4, apple10_nax=False)
    assert not should_use_mpp_int8_linear(512, 1536, 12288, bits=8, apple10_nax=False)
    assert should_use_mpp_w4a8(32, 1536, 12288, apple10_nax=True)
    assert not should_use_mpp_w8a8(512, 1536, 12288, apple10_nax=True)
    monkeypatch.setenv("FAST_SILICON_MPP_W8A8", "1")
    assert should_use_mpp_w8a8(512, 1536, 12288, apple10_nax=True)
    assert not should_use_mpp_int8_linear(512, 1536, 12288, bits=6, apple10_nax=True)

    # Default min_n=1536 preserves proven fast-gemma4 shapes (e.g. E2B down_proj 6144x1536)
    assert should_use_mpp_w8a8(128, 6144, 1536, apple10_nax=True, allow_w8a8=True)
    assert should_use_mpp_w8a8(128, 2880, 5120, apple10_nax=True, allow_w8a8=True)
    assert should_use_mpp_w8a8(128, 4096, 2880, apple10_nax=True, allow_w8a8=True)
    assert should_use_mpp_w8a8(128, 2880, 2880, apple10_nax=True, allow_w8a8=True)

    # Wide-output min_n=8192 gate: Qwen4 GDN_in_fused & QSA_in_fused PASS; out_proj 4096x2048 EXCLUDED
    assert should_use_mpp_w8a8(128, 2048, 12352, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert should_use_mpp_w8a8(512, 2048, 9856, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert should_use_mpp_w8a8(128, 2048, 8192, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert not should_use_mpp_w8a8(128, 2048, 8128, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert not should_use_mpp_w8a8(128, 4096, 2048, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert not should_use_mpp_w8a8(512, 4096, 2048, apple10_nax=True, allow_w8a8=True, min_n=8192)

    # should_use_mpp_int8_linear forwards allow_w8a8 and min_n for bits=8 without affecting bits=4
    assert should_use_mpp_int8_linear(128, 2048, 12352, bits=8, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert should_use_mpp_int8_linear(128, 2048, 9856, bits=8, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert not should_use_mpp_int8_linear(128, 4096, 2048, bits=8, apple10_nax=True, allow_w8a8=True, min_n=8192)
    assert should_use_mpp_int8_linear(64, 6144, 1536, bits=4, apple10_nax=True, min_n=8192)


def test_mpp_linear_wide_output_shape_guard_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared
    import fast_shared.metal_mpp_int8 as metal_mod
    from fast_shared.mpp_linear import (
        DEFAULT_W8A8_MIN_OUT_FEATURES,
        MppPackState,
        default_w8a8_min_out_features,
        is_wide_mpp_w8a8_shape,
    )

    assert DEFAULT_W8A8_MIN_OUT_FEATURES == 8192
    assert fast_shared.DEFAULT_W8A8_MIN_OUT_FEATURES == 8192
    assert fast_shared.is_wide_mpp_w8a8_shape is is_wide_mpp_w8a8_shape
    assert fast_shared.default_w8a8_min_out_features is default_w8a8_min_out_features

    # Under PACKS_META_ONLY=True (default): wide outputs pass, narrow >= 8M out_proj excluded
    monkeypatch.setattr(metal_mod, "PACKS_META_ONLY", True, raising=False)
    assert default_w8a8_min_out_features() == 8192
    assert is_wide_mpp_w8a8_shape(2048, 12352)
    assert is_wide_mpp_w8a8_shape(2048, 9856)
    assert is_wide_mpp_w8a8_shape(1536, 12288)
    assert is_wide_mpp_w8a8_shape(2048, 8192)
    assert not is_wide_mpp_w8a8_shape(4096, 2048)
    assert not is_wide_mpp_w8a8_shape(2048, 8128)
    assert not is_wide_mpp_w8a8_shape(2048, 8224)  # non-multiple of 64
    assert not is_wide_mpp_w8a8_shape(1024, 12288)  # k < 1536
    assert not is_wide_mpp_w8a8_shape(64, 64)
    assert not is_wide_mpp_w8a8_shape(0, 8192)

    # Explicit min_out_features override works in both directions
    assert is_wide_mpp_w8a8_shape(4096, 2048, min_out_features=2048)
    assert is_wide_mpp_w8a8_shape(6144, 1536, min_out_features=1536)
    assert not is_wide_mpp_w8a8_shape(2048, 9856, min_out_features=12288)
    assert is_wide_mpp_w8a8_shape(2048, 12352, min_out_features=12288)

    # Under PACKS_META_ONLY=False (legacy shadow packed weights), default relaxes to 1536 unless overridden
    monkeypatch.setattr(metal_mod, "PACKS_META_ONLY", False, raising=False)
    assert default_w8a8_min_out_features() == 1536
    assert is_wide_mpp_w8a8_shape(4096, 2048)
    assert not is_wide_mpp_w8a8_shape(4096, 2048, min_out_features=8192)

    # Default MppPackState.min_m_for enforces wide-output gate on bits=8 while preserving bits=4
    monkeypatch.setattr(metal_mod, "PACKS_META_ONLY", True, raising=False)
    st_default = MppPackState(apple10_nax=True, allow_w8a8=True)
    assert st_default.min_m_for(2048, 12352, 8) == 64
    assert st_default.min_m_for(2048, 9856, 8) == 64
    assert st_default.min_m_for(4096, 2048, 8) is None
    assert st_default.min_m_for(4096, 2048, 8, min_out_features=2048) == 64
    assert st_default.min_m_for(4096, 2048, 4) == 128

    st_off = MppPackState(apple10_nax=True, allow_w8a8=False)
    assert st_off.min_m_for(2048, 12352, 8) is None

    st_override = MppPackState(apple10_nax=True, allow_w8a8=True, min_out_features=2048)
    assert st_override.min_m_for(4096, 2048, 8) == 64
    assert st_override.min_m_for(2048, 1536, 8) is None


def test_mpp_linear_wrappers_wide_n_and_consumer_compat_cpu() -> None:
    import mlx.nn as nn

    from fast_shared.kv_quant import SpecBucketedLinearGroup
    from fast_shared.mpp_linear import (
        MppBucketedLinearGroup,
        MppPackState,
        MppQuantizedLinear,
        wrap_bucketed_group_if_mpp_eligible,
        wrap_linear_if_mpp_eligible,
        wrap_quantized_linears_with_mpp,
    )

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. wrap_linear_if_mpp_eligible under default wide-N guard
        st = MppPackState(apple10_nax=True, allow_w8a8=True)
        gdn_in = nn.QuantizedLinear(2048, 12352, bias=False, group_size=64, bits=8, mode="affine")
        qsa_in = nn.QuantizedLinear(2048, 9856, bias=False, group_size=64, bits=8, mode="affine")
        out_proj = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8, mode="affine")

        w_gdn_in = wrap_linear_if_mpp_eligible(gdn_in, st)
        w_qsa_in = wrap_linear_if_mpp_eligible(qsa_in, st)
        w_out_default = wrap_linear_if_mpp_eligible(out_proj, st)

        assert isinstance(w_gdn_in, MppQuantizedLinear)
        assert w_gdn_in._qualifies_for_m(128) is True
        assert w_gdn_in._qualifies_for_m(32) is False
        assert isinstance(w_qsa_in, MppQuantizedLinear)
        assert w_qsa_in._qualifies_for_m(128) is True
        assert w_out_default is out_proj

        # Explicit per-call min_out_features override wraps AND qualifies at runtime
        w_out_override = wrap_linear_if_mpp_eligible(out_proj, st, min_out_features=2048)
        assert isinstance(w_out_override, MppQuantizedLinear)
        assert w_out_override._qualifies_for_m(128) is True
        assert w_out_override._qualifies_for_m(32) is False

        # Tighter per-call min_out_features excludes 9856 while passing 12352
        assert wrap_linear_if_mpp_eligible(qsa_in, st, min_out_features=12288) is qsa_in
        assert isinstance(wrap_linear_if_mpp_eligible(gdn_in, st, min_out_features=12288), MppQuantizedLinear)

        # 2. wrap_quantized_linears_with_mpp default wide-N guard + explicit override
        class _Qwen4TrunkStub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gdn_in = nn.QuantizedLinear(2048, 12352, bias=False, group_size=64, bits=8, mode="affine")
                self.qsa_in = nn.QuantizedLinear(2048, 9856, bias=False, group_size=64, bits=8, mode="affine")
                self.gdn_out = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8, mode="affine")
                self.qsa_out = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8, mode="affine")

        trunk_def = _Qwen4TrunkStub()
        st_trunk = wrap_quantized_linears_with_mpp(trunk_def, apple10_nax=True, allow_w8a8=True)
        assert st_trunk.enabled is True
        assert isinstance(trunk_def.gdn_in, MppQuantizedLinear)
        assert isinstance(trunk_def.qsa_in, MppQuantizedLinear)
        assert isinstance(trunk_def.gdn_out, nn.QuantizedLinear)
        assert isinstance(trunk_def.qsa_out, nn.QuantizedLinear)

        trunk_override = _Qwen4TrunkStub()
        wrap_quantized_linears_with_mpp(
            trunk_override,
            apple10_nax=True,
            allow_w8a8=True,
            min_out_features=2048,
        )
        assert isinstance(trunk_override.gdn_in, MppQuantizedLinear)
        assert isinstance(trunk_override.qsa_in, MppQuantizedLinear)
        assert isinstance(trunk_override.gdn_out, MppQuantizedLinear)
        assert isinstance(trunk_override.qsa_out, MppQuantizedLinear)

        # 3. wrap_bucketed_group_if_mpp_eligible respects wide-N default and explicit override
        # Use distinct quant specs (bias=False vs bias=True) so SpecBucketedLinearGroup keeps 2 separate buckets.
        qsa_in_b = nn.QuantizedLinear(2048, 9856, bias=True, group_size=64, bits=8, mode="affine")
        wide_group = SpecBucketedLinearGroup([("gdn", gdn_in), ("qsa", qsa_in_b)])
        assert len(wide_group.buckets) == 2
        wrapped_wide_group = wrap_bucketed_group_if_mpp_eligible(wide_group, st)
        assert isinstance(wrapped_wide_group, MppBucketedLinearGroup)
        assert all(isinstance(b, MppQuantizedLinear) for b in wrapped_wide_group.buckets)

        # Mixed group (one wide 2048x12352 + one narrow 2048x2048): only the wide bucket wraps
        narrow_same_k = nn.QuantizedLinear(2048, 2048, bias=True, group_size=64, bits=8, mode="affine")
        mixed_group = SpecBucketedLinearGroup([("wide", gdn_in), ("narrow", narrow_same_k)])
        wrapped_mixed = wrap_bucketed_group_if_mpp_eligible(mixed_group, st)
        assert wrapped_mixed is mixed_group
        assert isinstance(wrapped_mixed.buckets[0], MppQuantizedLinear)
        assert isinstance(wrapped_mixed.buckets[1], nn.QuantizedLinear)

        narrow_a = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8, mode="affine")
        narrow_b = nn.QuantizedLinear(4096, 2048, bias=True, group_size=64, bits=8, mode="affine")
        narrow_group = SpecBucketedLinearGroup([("a", narrow_a), ("b", narrow_b)])
        assert len(narrow_group.buckets) == 2
        unwrapped_narrow = wrap_bucketed_group_if_mpp_eligible(narrow_group, st)
        assert unwrapped_narrow is narrow_group
        assert all(isinstance(b, nn.QuantizedLinear) for b in unwrapped_narrow.buckets)

        wrapped_narrow_override = wrap_bucketed_group_if_mpp_eligible(narrow_group, st, min_out_features=2048)
        assert isinstance(wrapped_narrow_override, MppBucketedLinearGroup)
        assert all(isinstance(b, MppQuantizedLinear) for b in wrapped_narrow_override.buckets)
        assert all(b._qualifies_for_m(128) for b in wrapped_narrow_override.buckets)

        # 4. Consumer compatibility: calibrated min_m_fn (fast-pplx / OvisOCR2) and is_eligible_fn (fast-qwen3)
        #    keep proven narrow-output shapes (1024x7168, 3584x1024, 1024x5120) intact unless capped explicitly.
        def _medium_min_m(k: int, n: int, b: int) -> int | None:
            if b == 8 and (k % 64) == 0 and (n % 64) == 0 and min(k, n) >= 1024 and max(k, n) >= 3584 and (k * n) >= 3_600_000:
                return 128
            return None

        class _MediumConsumerStub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up = nn.QuantizedLinear(1024, 7168, bias=False, group_size=64, bits=8, mode="affine")
                self.down_proj = nn.QuantizedLinear(3584, 1024, bias=False, group_size=64, bits=8, mode="affine")
                self.qkv_proj = nn.QuantizedLinear(1024, 5120, bias=False, group_size=64, bits=8, mode="affine")

        med_blk = _MediumConsumerStub()
        st_med = wrap_quantized_linears_with_mpp(med_blk, min_m_fn=_medium_min_m, apple10_nax=True, allow_w8a8=True)
        assert isinstance(med_blk.gate_up, MppQuantizedLinear) and med_blk.gate_up._qualifies_for_m(128)
        assert isinstance(med_blk.down_proj, MppQuantizedLinear) and med_blk.down_proj._qualifies_for_m(128)
        assert isinstance(med_blk.qkv_proj, MppQuantizedLinear) and med_blk.qkv_proj._qualifies_for_m(128)
        assert st_med.min_m_for(1024, 7168, 8) == 128

        # Explicit is_eligible_fn (fast-qwen3 pattern) stays unaffected when min_out_features is omitted
        qwen_down = nn.QuantizedLinear(3584, 1024, bias=False, group_size=64, bits=8, mode="affine")
        w_qwen = wrap_linear_if_mpp_eligible(
            qwen_down,
            st_med,
            is_eligible_fn=lambda k, n, b: _medium_min_m(k, n, b) is not None,
        )
        assert isinstance(w_qwen, MppQuantizedLinear)
        # Explicit min_out_features cap still filters even with min_m_fn/is_eligible_fn
        assert wrap_linear_if_mpp_eligible(qwen_down, st_med, min_out_features=8192) is qwen_down
    finally:
        mx.set_default_device(prev_dev)
