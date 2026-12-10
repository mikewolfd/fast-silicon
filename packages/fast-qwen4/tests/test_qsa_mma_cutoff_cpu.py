"""Pure-CPU dispatch & boundary tests for `fs-gty4` bf16 QSA sparse MMA cutoff (3072) and `_GQA8_MMA_MIN_BT=16`."""

from __future__ import annotations

from collections.abc import Iterator

import mlx.core as mx
import pytest

from fast_qwen4 import _qsa_prefill as qsa_pf
from fast_qwen4 import qsa as qsa_mod
from fast_qwen4.qsa import BatchQSAKVCache, QSASelection, Qwen4SparseAttention


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def test_fs_gty4_cutoff_constants_and_mma_source_cpu() -> None:
    """Verify `fs-gty4` Part A/B default constants and MMA codegen invariants on pure CPU."""
    assert qsa_mod._MASKED_SDPA_MAX_KEYS == 8192
    assert qsa_mod._BF16_SMALL_T_SPARSE_MAX_T == 16
    assert qsa_mod._BF16_MMA_SPARSE_MIN_KEYS == 3072
    assert qsa_pf._GQA8_MMA_MIN_BT == 16
    assert qsa_pf._GQA8_MMA_NSG_BY_BITS == {16: 4, 8: 4, 4: 2}
    for bits in (16, 8, 4):
        src, in_names = qsa_pf._gqa8_mma_source(bits, qsa_pf._GQA8_MMA_NSG_BY_BITS[bits])
        assert "simdgroup_multiply_accumulate" in src
        assert len(in_names) == (8 if bits == 16 else 12)


@pytest.mark.parametrize(
    ("b", "sub_b", "t", "sub_key_len", "expected"),
    [
        # L <= 2048: never bypasses (stays dense / masked_dense)
        (1, 1, 2, 2048, False),
        (1, 1, 16, 2048, False),
        (1, 1, 64, 2048, False),
        # 2048 < L < 3072: small-T B=1 (2..16) bypasses; T >= 17 and B > 1 stay on _masked_dense
        (1, 1, 1, 2560, False),
        (1, 1, 2, 2049, True),
        (1, 1, 16, 2560, True),
        (1, 1, 17, 2560, False),
        (1, 1, 24, 3071, False),
        (1, 1, 64, 3071, False),
        (1, 1, 512, 3071, False),
        (2, 2, 16, 3071, False),
        # L >= 3072: Part A + Part B routes sub_b*t >= 16 (and B=1 small-T 2..15) to indexed_prefill
        (1, 1, 1, 3072, False),
        (1, 1, 2, 3072, True),
        (1, 1, 15, 3072, True),
        (1, 1, 16, 3072, True),
        (1, 1, 17, 3072, True),
        (1, 1, 24, 3072, True),
        (1, 1, 31, 3072, True),
        (1, 1, 32, 3072, True),
        (1, 1, 64, 4096, True),
        (1, 1, 512, 8192, True),
        # B > 1 unpadded: gated strictly on sub_b * t >= 16 and L >= 3072
        (2, 2, 7, 4096, False),
        (2, 2, 8, 3072, True),
        (2, 2, 16, 4096, True),
        # Mixed batch (b=2, only sub_b=1 sparse row): uses sub_b*t, NOT b*t
        (2, 1, 8, 4096, False),
        (2, 1, 15, 4096, False),
        (2, 1, 16, 3072, True),
        # B=16, T=1 batched decode: t > 1 guard blocks even if sub_b*t == 16
        (16, 16, 1, 4096, False),
    ],
)
def test_should_use_bf16_sparse_indexed_prefill_2d_matrix_cpu(
    b: int,
    sub_b: int,
    t: int,
    sub_key_len: int,
    expected: bool,
) -> None:
    """Verify exact 2D `(L, sub_b*T)` dispatch matrix for `_should_use_bf16_sparse_indexed_prefill`."""
    got = qsa_mod._should_use_bf16_sparse_indexed_prefill(
        indexed_ok=True,
        is_quant_bank=False,
        exact=False,
        has_cache=True,
        any_padded=False,
        sub_ragged=False,
        q_dtype=mx.bfloat16,
        n_heads=16,
        n_kv_heads=2,
        ratio=4,
        b=b,
        sub_b=sub_b,
        t=t,
        sub_key_len=sub_key_len,
    )
    assert got is expected


def test_should_use_bf16_sparse_indexed_prefill_guards_and_live_knobs_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every negative guard and live monkeypatch coupling to `_qsa_prefill._GQA8_MMA_MIN_BT`."""
    base = dict(
        indexed_ok=True,
        is_quant_bank=False,
        exact=False,
        has_cache=True,
        any_padded=False,
        sub_ragged=False,
        q_dtype=mx.bfloat16,
        n_heads=16,
        n_kv_heads=2,
        ratio=4,
        b=1,
        sub_b=1,
        t=64,
        sub_key_len=4096,
    )
    assert qsa_mod._should_use_bf16_sparse_indexed_prefill(**base) is True

    negatives = [
        {"indexed_ok": False},
        {"is_quant_bank": True},
        {"exact": True},
        {"has_cache": False},
        {"any_padded": True},
        {"sub_ragged": True},
        {"q_dtype": mx.float16},
        {"q_dtype": mx.float32},
        {"n_heads": 8, "n_kv_heads": 2},
        {"n_heads": 16, "n_kv_heads": 0},
        {"ratio": 2},
    ]
    for override in negatives:
        assert qsa_mod._should_use_bf16_sparse_indexed_prefill(**(base | override)) is False

    # Live coupling to `_qsa_prefill._GQA8_MMA_MIN_BT` (no stale imported int copy!)
    with monkeypatch.context() as mp:
        mp.setattr(qsa_pf, "_GQA8_MMA_MIN_BT", 32)
        assert qsa_mod._should_use_bf16_sparse_indexed_prefill(**(base | {"t": 24})) is False
        assert qsa_mod._should_use_bf16_sparse_indexed_prefill(**(base | {"t": 32})) is True

    # Live coupling to `_BF16_MMA_SPARSE_MIN_KEYS`
    with monkeypatch.context() as mp:
        mp.setattr(qsa_mod, "_BF16_MMA_SPARSE_MIN_KEYS", 10**9)
        assert qsa_mod._should_use_bf16_sparse_indexed_prefill(**base) is False


def test_indexed_prefill_part_b_dispatch_routing_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_qsa_prefill.indexed_prefill` routes `bt>=16` to MMA and `bt<16` to Split-K on pure CPU."""
    events: list[tuple[str, tuple]] = []

    def _make_stub(tag: str, meta: tuple):
        def _run(*, output_shapes, output_dtypes, **kwargs):
            events.append((tag, meta + (tuple(kwargs.get("template", ())),)))
            return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]

        return _run

    monkeypatch.setattr(qsa_pf, "_gqa8_mma_kernel", lambda bits, n_sg: _make_stub("mma", (bits, n_sg)))
    monkeypatch.setattr(qsa_pf, "_gqa8_bf16_kernel", lambda splitk: _make_stub("bf16_partA", (splitk,)))
    monkeypatch.setattr(qsa_pf, "_gqa8_quant_kernel", lambda bits, splitk: _make_stub("quant_partA", (bits, splitk)))
    monkeypatch.setattr(qsa_pf, "_splitk_reduce_kernel", lambda: _make_stub("splitk_reduce", ()))
    monkeypatch.setattr(qsa_pf, "_quant_kernel", lambda bits, has_bf16_window=False: _make_stub("quant_gen", (bits, has_bf16_window)))

    k_bf16 = mx.zeros((1, 64, 2, 256), dtype=mx.bfloat16)
    v_bf16 = mx.zeros((1, 64, 2, 256), dtype=mx.bfloat16)
    k_q8 = (mx.zeros((1, 64, 2, 64), dtype=mx.uint32), mx.ones((1, 64, 2, 4), dtype=mx.bfloat16), mx.zeros((1, 64, 2, 4), dtype=mx.bfloat16))
    v_q8 = k_q8
    k_q4 = (mx.zeros((1, 64, 2, 32), dtype=mx.uint32), mx.ones((1, 64, 2, 4), dtype=mx.bfloat16), mx.zeros((1, 64, 2, 4), dtype=mx.bfloat16))
    v_q4 = k_q4
    pad = mx.zeros((1,), dtype=mx.int32)

    def _sel(t_q: int) -> QSASelection:
        blocks = mx.zeros((1, t_q, 16), dtype=mx.int32)
        ends = mx.full((1, t_q), 64, dtype=mx.int32)
        comp = mx.full((1, t_q), 16, dtype=mx.int32)
        return QSASelection(blocks, comp, ends, pad, 4, 64)

    # bt=15 stays on Split-K Part A; bt in {16, 17, 24, 31, 32} routes to MMA for bf16/q8/q4
    for t_q, want_tag in ((15, "bf16_partA"), (16, "mma"), (17, "mma"), (24, "mma"), (31, "mma"), (32, "mma")):
        events.clear()
        q = mx.zeros((1, 16, t_q, 256), dtype=mx.bfloat16)
        sel = _sel(t_q)
        qsa_pf.indexed_prefill(q, k_bf16, v_bf16, (0,), sel.ends, pad, 0.0625, sel)
        assert events[0][0] == want_tag, f"bf16 T={t_q}: got {events}"
        if want_tag == "mma":
            assert events[0][1][:2] == (16, 4)

    for bits_val, k_q, v_q, want_sg in ((8, k_q8, v_q8, 4), (4, k_q4, v_q4, 2)):
        for t_q in (16, 17, 24, 31):
            events.clear()
            q = mx.zeros((1, 16, t_q, 256), dtype=mx.bfloat16)
            sel = _sel(t_q)
            qsa_pf.indexed_prefill(q, k_q, v_q, (0,), sel.ends, pad, 0.0625, sel, bits=bits_val)
            assert events == [("mma", (bits_val, want_sg, events[0][1][2]))]

    # fp32 at bt=16 stays on Split-K (MMA is bf16/fp16 only)
    events.clear()
    q_f32 = mx.zeros((1, 16, 16, 256), dtype=mx.float32)  # guard: allow-fp32
    sel16 = _sel(16)
    qsa_pf.indexed_prefill(q_f32, k_bf16, v_bf16, (0,), sel16.ends, pad, 0.0625, sel16)
    assert events[0][0] == "bf16_partA"

    # Quantized with BF16 window overlay stays on general _quant_kernel (has_bf16_window=True)
    events.clear()
    q16 = mx.zeros((1, 16, 16, 256), dtype=mx.bfloat16)
    sink = mx.zeros((1, 8, 2, 256), dtype=mx.bfloat16)
    qsa_pf.indexed_prefill(
        q16, k_q4, v_q4, (0,), sel16.ends, pad, 0.0625, sel16,
        bits=4, k_sink_bf16=sink, v_sink_bf16=sink, sink_lens=mx.array([8], dtype=mx.int32),
    )
    assert events[0][0] == "quant_gen" and events[0][1][:2] == (4, True)


def test_qsa_call_end_to_end_wiring_and_cpu_safety_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `Qwen4SparseAttention.__call__` wires `sub_key_len`/`sub_b*t` accurately and stays Metal-free on CPU."""
    layer = Qwen4SparseAttention(
        hidden_size=64,
        n_heads=16,
        n_kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=512,
    )
    layer.set_dtype(mx.bfloat16)

    # 1. Real CPU device must NEVER call indexed_prefill (indexed_ok=False)
    ip_hits = 0
    md_hits = 0

    def _stub_ip(q, *args, **kwargs):
        nonlocal ip_hits
        ip_hits += 1
        b_s, h_s, t_s, d_s = q.shape
        return mx.zeros((b_s, t_s, h_s * d_s), dtype=q.dtype)

    def _stub_md(q, *args, **kwargs):
        nonlocal md_hits
        md_hits += 1
        b_s, h_s, t_s, d_s = q.shape
        return mx.zeros((b_s, t_s, h_s * d_s), dtype=q.dtype)

    monkeypatch.setattr(qsa_mod, "indexed_prefill", _stub_ip)
    monkeypatch.setattr(layer, "_masked_dense", _stub_md)

    def _run_case(pre_len: int, t_q: int, *, b_sz: int = 1, pads: list[int] | None = None, fake_gpu: bool = True):
        nonlocal ip_hits, md_hits
        ip_hits = 0
        md_hits = 0
        pads_l = [0] * b_sz if pads is None else pads
        cap = pre_len + t_q + max(pads_l) + 16
        cache = BatchQSAKVCache(
            b_sz,
            cap,
            n_kv_heads=2,
            head_dim=256,
            index_head_dim=128,
            compress_ratio=4,
            left_padding=pads_l,
            dtype=mx.bfloat16,
            kv_mode="bf16",
        )
        for s in range(b_sz):
            cache.offsets[s] = pads_l[s] + pre_len
        cache._indexer = layer.indexer
        x = mx.zeros((b_sz, t_q, 64), dtype=mx.bfloat16)
        with monkeypatch.context() as mp:
            if fake_gpu:
                mp.setattr(qsa_mod.mx, "default_device", lambda: mx.gpu)
                mp.setattr(qsa_mod.mx.metal, "is_available", lambda: True)
                mp.setattr(qsa_mod.b1, "qsa_gate_b1", lambda o, g: o * mx.sigmoid(g))
                mp.setattr(qsa_mod.Qwen4RotaryEmbedding, "__call__", lambda self, t_in, pos: t_in)
                mp.setattr(
                    qsa_mod.b1,
                    "qsa_prep_b1",
                    lambda q_raw, k_raw, *_a, **_k: (
                        mx.zeros((1, 16, t_q, 256), dtype=mx.bfloat16),
                        mx.zeros((1, t_q, 4096), dtype=mx.bfloat16),
                        mx.zeros((1, t_q, 2, 256), dtype=mx.bfloat16),
                    ),
                )
            # Fast stubbed indexer selection so CPU test completes in milliseconds
            mp.setattr(
                layer.indexer,
                "select",
                lambda iq, pooled, pos, ends, pad_arr, key_len: QSASelection(
                    mx.zeros((iq.shape[0], iq.shape[1], 512), dtype=mx.int32),
                    mx.maximum(ends - pad_arr[:, None], 0) // 4,
                    ends,
                    pad_arr,
                    4,
                    key_len,
                ),
            )
            out = layer(x, cache=cache, exact=False)
            mx.eval(out)  # guard: allow-eval
        return ip_hits, md_hits

    # On real CPU (fake_gpu=False), L=4096 T=32 stays on _masked_dense
    assert _run_case(4064, 32, fake_gpu=False) == (0, 1)
    # On simulated Metal GPU:
    # - L=3071 (< 3072), T=24 -> stays on _masked_dense
    assert _run_case(3047, 24, fake_gpu=True) == (0, 1)
    # - L=3072 (>= 3072), T=16 -> routes to indexed_prefill
    assert _run_case(3056, 16, fake_gpu=True) == (1, 0)
    # - L=3072 (>= 3072), T=17 -> routes to indexed_prefill (Part B closes T=17..31 gap)
    assert _run_case(3055, 17, fake_gpu=True) == (1, 0)
    # - L=4096 (>= 3072), T=64 -> routes to indexed_prefill
    assert _run_case(4032, 64, fake_gpu=True) == (1, 0)
    # - B=2 unpadded L=3072 T=8 (bt=16) -> routes to indexed_prefill
    assert _run_case(3064, 8, b_sz=2, fake_gpu=True) == (1, 0)
    # - B=2 unpadded L=3072 T=7 (bt=14 < 16) -> stays on _masked_dense
    assert _run_case(3065, 7, b_sz=2, fake_gpu=True) == (0, 1)
    # - B=2 padded L=4096 T=32 -> stays on _masked_dense
    assert _run_case(4064, 32, b_sz=2, pads=[3, 7], fake_gpu=True) == (0, 1)
