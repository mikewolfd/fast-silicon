"""The bounded builder preserves the v3 output of the original fit on the same platform."""

import numpy as np
import pytest
from fast_shared import _vpack_pq4d_builder as builder
from fast_shared import vpack_compressed as vp


@pytest.mark.parametrize(
    "precision,n", [("packed10", 1025), ("fp16", 257), (None, 5), ("packed10", 0), ("fp16", 21)]
)
@pytest.mark.parametrize(
    "metal",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not vp.metal_available(), reason="Apple Metal required"
            ),
        ),
    ],
)
def test_bounded_buffers_equal_reference(monkeypatch, precision, n, metal):
    rng = np.random.default_rng(99)
    # Strided FP64 input exercises chunked conversion and noncontiguous input.
    raw = rng.normal(size=(n, 256))[:, ::2]
    raw[::17] = 0
    if n == 21:
        raw[:] = 0
    kwargs = dict(
        codec="pq4d_c16",
        fwht_seed=7,
        pq_iters=3,
        rerank_precision=precision,
        include_rerank_fp16=precision == "fp16",
        use_metal=metal,
    )
    if precision == "fp16":
        kwargs["doc_offsets"] = [0, n]
    monkeypatch.setattr(builder, "BOUNDED_BUILD_THRESHOLD_BYTES", 1 << 60)
    ref = vp.CompressedVPackIndex.build(raw, **kwargs)
    monkeypatch.setattr(builder, "BOUNDED_BUILD_THRESHOLD_BYTES", -1)
    monkeypatch.setattr(builder, "_GROUP", 256)
    got = vp.CompressedVPackIndex.build(raw, **kwargs)
    for name in ("mu_f32", "codebook_f32", "codes_u32", "scale_bias_f16", "rerank_fp16", "doc_offsets_i32"):
        np.testing.assert_array_equal(getattr(got, name), getattr(ref, name), err_msg=name)
    if precision == "packed10":
        for name in ("high", "low", "scales"):
            np.testing.assert_equal(getattr(got.rerank_packed10, name), getattr(ref.rerank_packed10, name))
