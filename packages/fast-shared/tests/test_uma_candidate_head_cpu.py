"""CPU unit tests for zero-copy UmaCandidateHeadView (`fs-9pxn`)."""

from __future__ import annotations

import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.cold_head import UMA_CANDIDATE_MAX_K, UmaCandidateHeadView


def test_uma_candidate_head_dense_bf16_and_softcap() -> None:
    mx.random.seed(7)
    emb = nn.Embedding(128, 64)
    emb.weight = emb.weight.astype(mx.bfloat16)
    mx.eval(emb.weight)

    view = UmaCandidateHeadView(emb)
    assert view.supported
    assert not view.is_quant
    assert view.vocab_size == 128
    assert view.in_dim == 64

    x = mx.random.normal((64,)).astype(mx.bfloat16)
    mx.eval(x)

    # Full GPU reference (exact BF16 matmul + FP32 softcap matching fast-gemma4)
    ref_raw = (x.reshape(1, 64) @ emb.weight.T).reshape(-1)
    mx.eval(ref_raw)
    ref_np = np.asarray(ref_raw.astype(mx.float32))
    sc = 30.0
    ref_sc = np.tanh(ref_np * (1.0 / sc)) * sc

    # Reversed strided + duplicates + out-of-bounds
    cids = np.array([100, 5, 5, -1, 128, 42, 0][::-1], dtype=np.int64)
    got_raw = view.score_1d(x, cids, softcap=None, round_to_bf16=True)
    got_sc = view.score_1d(x, cids, softcap=sc, round_to_bf16=True)
    assert got_raw is not None and got_sc is not None

    for idx, cid in enumerate(cids):
        if cid < 0 or cid >= 128:
            assert got_raw[idx] == -np.inf
            assert got_sc[idx] == -np.inf
        else:
            assert np.isclose(got_raw[idx], ref_np[cid], atol=1e-2, rtol=1e-2)
            assert np.isclose(got_sc[idx], ref_sc[cid], atol=1e-2, rtol=1e-2)


def test_uma_candidate_head_quantized_4bit_and_8bit_parity() -> None:
    for bits in (4, 8):
        mx.random.seed(11 + bits)
        w = mx.random.normal((96, 128)).astype(mx.bfloat16)
        wq, scales, biases = mx.quantize(w, group_size=64, bits=bits, mode="affine")
        mx.eval(wq, scales, biases)
        mod = types.SimpleNamespace(
            weight=wq,
            scales=scales,
            biases=biases,
            group_size=64,
            bits=bits,
            mode="affine",
            is_quantized=True,
        )
        view = UmaCandidateHeadView(mod)
        assert view.supported and view.is_quant and view.bits == bits

        x = mx.random.normal((128,)).astype(mx.bfloat16)
        mx.eval(x)
        ref = mx.quantized_matmul(
            x.reshape(1, 128),
            wq,
            scales=scales,
            biases=biases,
            transpose=True,
            group_size=64,
            bits=bits,
            mode="affine",
        ).reshape(-1)
        mx.eval(ref)
        ref_np = np.asarray(ref.astype(mx.float32))

        cids = np.array([95, 17, 0, 17, 63], dtype=np.int32)
        got = view.score_1d(x, cids, round_to_bf16=True)
        assert got is not None
        assert np.max(np.abs(got - ref_np[cids])) <= 5e-2


def test_uma_candidate_head_boundaries_and_fallback_guards() -> None:
    mx.random.seed(19)
    emb = nn.Embedding(256, 64)
    mx.eval(emb.weight)
    view = UmaCandidateHeadView(emb)
    x = mx.random.normal((64,)).astype(mx.float32)
    mx.eval(x)

    # Empty & all-OOB
    empty = view.score_1d(x, np.array([], dtype=np.int32))
    assert empty is not None and empty.shape == (0,)
    oob = view.score_1d(x, np.array([-3, 256, 999], dtype=np.int32))
    assert oob is not None and np.all(oob == -np.inf)

    # K > max_k returns None (defers to GPU MLX)
    assert view.score_1d(x, np.arange(UMA_CANDIDATE_MAX_K + 1, dtype=np.int32)) is None

    # Wrong input dim returns None
    bad_x = mx.zeros((32,), dtype=mx.float32)
    mx.eval(bad_x)
    assert view.score_1d(bad_x, np.array([0, 1], dtype=np.int32)) is None

    # Biased linear & unsupported quant mode rejected cleanly
    lin = nn.Linear(64, 32, bias=True)
    mx.eval(lin.weight, lin.bias)
    assert not UmaCandidateHeadView(lin).supported

    mxfp4_stub = types.SimpleNamespace(
        weight=mx.zeros((32, 4), dtype=mx.uint32),
        scales=mx.zeros((32, 1), dtype=mx.uint8),
        biases=None,
        group_size=32,
        bits=4,
        mode="mxfp4",
        is_quantized=True,
    )
    assert not UmaCandidateHeadView(mxfp4_stub).supported

    # Permutation support (`old_to_perm`)
    perm = np.arange(255, -1, -1, dtype=np.int32)
    emb.old_to_perm = perm
    pview = UmaCandidateHeadView(emb)
    assert pview.supported
    w_np = np.asarray(emb.weight)
    x_np = np.asarray(x)
    got_p = pview.score_1d(x, np.array([0, 7], dtype=np.int32))
    assert got_p is not None
    np.testing.assert_allclose(got_p, np.array([w_np[255] @ x_np, w_np[248] @ x_np]), atol=1e-5)
