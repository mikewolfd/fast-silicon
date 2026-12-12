"""Opt-in E8 encoder compatibility at build, append, write and reopen boundaries."""

import numpy as np
import pytest
from fast_shared import vpack_compressed as vp


def embeddings(n, dim=128):
    rng = np.random.default_rng(98)
    x = rng.normal(size=(n, dim)).astype(np.float32) / np.float32(np.sqrt(dim))
    x[0:1] = np.float32(0.0)
    x[1:2] = np.float32(-0.0)
    x[3:12] = np.rint(x[3:12] * 8) / 8
    return x


def equal(left, right):
    for a, b in zip(left, right, strict=True):
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))


def test_fused_cpu_fallback_and_wrong_codec(tmp_path):
    x = embeddings(110)
    equal(
        vp.encode_e8_2b(x, use_metal=False),
        vp.encode_e8_2b(x, use_metal=False, fused=True),
    )
    with pytest.raises(ValueError, match="requires codec=e8_2b"):
        vp.CompressedVPackIndex.build(
            x, codec="e8q_c4", e8_fused_encode=True, use_metal=False
        )
    ix = vp.CompressedVPackIndex.from_vectors(
        x, codec="e8_2b", e8_fused_encode=True, use_metal=False
    )
    with pytest.raises(ValueError, match="building from vectors"):
        vp.write_vpack_v3(tmp_path / "index.vpack", ix, e8_fused_encode=True)


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize(
    "n,dim,symmetric,alphas",
    [
        (0, 128, True, (0.85, 0.95, 1.05, 1.15)),
        (255, 384, True, (0.85, 0.95, 1.05, 1.15)),
        (256, 512, False, (0.85, 0.95, 1.05, 1.15)),
        (259, 128, True, (1.0, 0.9, 1.0, 0.85)),
        (4097, 768, True, (0.85, 0.95, 1.05, 1.15)),
        (257, 2048, True, (0.85, 0.95, 1.05, 1.15)),
    ],
)
def test_fused_metal_fallbacks_and_ties(n, dim, symmetric, alphas):
    x = embeddings(n, dim)
    kw = dict(use_metal=True, alpha_grid=alphas, symmetric=symmetric)
    equal(vp.encode_e8_2b(x, **kw), vp.encode_e8_2b(x, **kw, fused=True))


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
def test_fused_public_write_append_and_reopen(tmp_path):
    x = embeddings(601)
    path = tmp_path / "e8.vpack"
    vp.write_vpack_v3(
        path, x[:302], codec="e8_2b", e8_fused_encode=True, use_metal=True
    )
    base = vp.CompressedVPackIndex.build(x[:302], codec="e8_2b", use_metal=True)
    optimized = vp.CompressedVPackIndex.build(
        x[:302], codec="e8_2b", e8_fused_encode=True, use_metal=True
    )
    with vp.open_vpack_v3(path) as mmap:
        equal(
            (mmap.index.codes_u32, mmap.index.scale_bias_f16),
            (base.codes_u32, base.scale_bias_f16),
        )
    base.append(x[302:], use_metal=True)
    optimized.append(x[302:], use_metal=True, e8_fused_encode=True)
    equal(
        (base.codes_u32, base.scale_bias_f16),
        (optimized.codes_u32, optimized.scale_bias_f16),
    )
    equal(
        base.search_dense(x[20:24], k=5, use_metal=True),
        optimized.search_dense(x[20:24], k=5, use_metal=True),
    )


def test_fused_option_reaches_encoder_from_all_constructors(tmp_path, monkeypatch):
    from fast_shared import build_compressed_index
    from fast_shared.refspec_bridge import write_vpack

    rows = embeddings(97)
    selected = []
    encoder = vp.encode_e8_2b

    def record(*args, **kwargs):
        selected.append(kwargs["fused"])
        return encoder(*args, **kwargs)

    monkeypatch.setattr(vp, "encode_e8_2b", record)
    empty = vp.CompressedVPackIndex.build(rows[:0], codec="e8_2b", use_metal=False)
    empty.append(rows, e8_fused_encode=True, use_metal=False)
    built = build_compressed_index(
        rows, codec="e8_2b", e8_fused_encode=True, use_metal=False
    )
    path = tmp_path / "generic.vpack"
    write_vpack(path, rows, mode="e8_2b", e8_fused_encode=True, use_metal=False)
    assert selected == [True, True, True]
    with vp.open_vpack_v3(path) as mapped:
        for index in (built, mapped.index):
            equal(
                (empty.codes_u32, empty.scale_bias_f16),
                (index.codes_u32, index.scale_bias_f16),
            )
    with pytest.raises(ValueError, match="requires mode=e8_2b"):
        write_vpack(path, rows, mode="binary_i8", e8_fused_encode=True)
