"""Model-free Qwen4 primitive tests. Metal runs when present, without a checkpoint."""

import math
from threading import Event

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.prefix_tree import PrefixTree

from fast_qwen4.hc import Qwen4GatedResidual, Qwen4RMSNorm, hc_write
from fast_qwen4.ple import (
    DiskBackedShardedEmbedding,
    NGramHasher,
    PLEState,
    PrefillPLEPrefetcher,
    Qwen4PLELayer,
    SafeTensorMMap,
    _shift_right_ignore_eos,
    _splitmix64,
    build_ple_sidecar,
    dilated_depthwise_conv1d,
    should_use_ple_mmap,
    should_use_ple_nocache,
)
from fast_qwen4.qsa import (
    BatchQSAKVCache,
    QSAKVCache,
    Qwen4RotaryEmbedding,
    Qwen4SparseAttention,
)

PREFIX = "layers.1.ple.ple_embedding.ngram_embedding"
EOS = 248044


@pytest.fixture(autouse=True)
def seed():
    mx.random.seed(2026)


@pytest.fixture
def cpu_device():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(device)


def rand(shape, dtype=mx.bfloat16):
    return mx.random.normal(shape, dtype=dtype)


def exact(a, b):
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert mx.array_equal(a, b).item()


def bf16_from_bits(bits):
    return mx.array(bits, dtype=mx.uint16).view(mx.bfloat16)


@pytest.mark.parametrize("group", [None, 2048])
def test_grouped_rmsnorm_keeps_fp32_one_plus_weight(group):
    norm = Qwen4RMSNorm(8192, group_size=group)
    x = rand((1, 2, 8192)) * mx.repeat(mx.array([1, 4, 2, 8], dtype=mx.bfloat16), 2048)
    norm.weight = mx.full((8192,), 0.002, dtype=mx.bfloat16)
    xf = x.astype(mx.float32).reshape((1, 2, 4, 2048) if group else (1, 2, 8192))
    unweighted = mx.fast.rms_norm(xf, None, 1e-6).reshape(x.shape)
    scale = 1.0 + norm.weight.astype(mx.float32)
    exact(norm(x), (unweighted * scale).astype(x.dtype))
    assert not mx.array_equal(
        norm(x), (unweighted * scale.astype(mx.bfloat16)).astype(x.dtype)
    ).item()
    assert norm.scale is norm.scale
    norm.weight = mx.full((8192,), -0.006, dtype=mx.bfloat16)
    exact(
        norm(x), (unweighted * (1.0 + norm.weight.astype(mx.float32))).astype(x.dtype)
    )
    assert list(norm.parameters()) == ["weight"]


@pytest.mark.parametrize("kind", ["dense", "quantized", "mixed"])
def test_hyper_connection_pack_and_write(kind, cpu_device):
    layer = Qwen4GatedResidual(64, hc_lowrank=32)
    layer.apply(lambda w: w.astype(mx.bfloat16))
    if kind == "quantized":
        nn.quantize(layer, group_size=32, bits=4)
    elif kind == "mixed":
        layer.block_inject_weight = layer.block_inject_weight.to_quantized(
            group_size=32, bits=8
        )
    x = rand((2, 7, 256))
    normed = layer.hc_norm(x)
    expected_mix = layer.input_mix_weight_up(
        nn.silu(layer.input_mix_weight_down(normed) / 4)
    )
    expected_mix = mx.mean(
        mx.sigmoid(expected_mix.reshape(2, 7, 4, 64)) * normed.reshape(2, 7, 4, 64),
        axis=-2,
    )
    expected_inject = 2 * mx.sigmoid(layer.block_inject_weight(normed) / 4)
    orig = layer(x)
    exact(orig[0], expected_mix)
    exact(orig[2], expected_inject)
    leaf_names = list(layer.parameters())
    layer.pack()
    assert list(layer.parameters()) == leaf_names
    assert sum(g.num_gemms for g in layer._packed) == (2 if kind == "mixed" else 1)
    for unfused, packed in zip(orig, layer(x)):
        exact(unfused, packed)
    for dtype in (mx.bfloat16, mx.float32):
        branch = rand((2, 7, 64), dtype=dtype)
        expected = x + (branch[..., None, :] * orig[2][..., None]).reshape(x.shape)
        exact(hc_write(x, branch, orig[2]), expected)
    assert Qwen4GatedResidual(64, use_combine=False)(x).shape == (2, 7, 64)


def test_splitmix_hash_and_eos_history():
    assert [_splitmix64(i) for i in range(3)] == [
        0xE220A8397B1DCDAF,
        0x910A2DEC89025CC1,
        0x975835DE1C9756CE,
    ]
    hasher = NGramHasher(vocab_size_base=11, heads_per_ngram=2, ple_layer_index=1)
    np.testing.assert_array_equal(hasher.moduli, [23, 29, 31, 37])
    # Derived separately from the reference's 64-bit wrap and odd multiplier rule.
    assert hasher.layer_multipliers.tolist() == [
        3352040966061,
        19752442147475,
        10742103100073,
    ]
    tokens = np.array([[3, 4, EOS, 6, 7, 8, EOS], [EOS, 17, 0, EOS, EOS, 1, 2]])
    expected = np.empty((*tokens.shape, 4), np.int64)
    for shift in (1, 2, 5):
        shifted = _shift_right_ignore_eos(tokens, shift, EOS)
        for b, row in enumerate(tokens.tolist()):
            for t in range(len(row)):
                wanted = (
                    EOS if t < shift or EOS in row[t - shift : t] else row[t - shift]
                )
                assert shifted[b, t] == wanted
    for b, row in enumerate(tokens.tolist()):
        for t, token in enumerate(row):
            mix = token * int(hasher.layer_multipliers[0])
            for n in (1, 2):
                prior = EOS if t < n or EOS in row[t - n : t] else row[t - n]
                mix ^= prior * int(hasher.layer_multipliers[n])
                for head in range(2 * n - 2, 2 * n):
                    expected[b, t, head] = (
                        mix % hasher.moduli[head] + hasher.offsets[head]
                    )
    prefill, final = hasher.hash(tokens)
    np.testing.assert_array_equal(prefill, expected)
    history = None
    for t in range(tokens.shape[1]):
        ids, history = hasher.hash(tokens[:, t : t + 1], history)
        np.testing.assert_array_equal(ids, expected[:, t : t + 1])
    np.testing.assert_array_equal(history, final)
    empty, unchanged = hasher.hash(tokens[:, :0], history)
    assert empty.shape == (2, 0, 4)
    np.testing.assert_array_equal(unchanged, history)


@pytest.mark.parametrize("mode", ["q4", "bf16", "f16", "int8"])
def test_disk_embedding_and_prefill(tmp_path, mode, monkeypatch):
    hasher = NGramHasher(vocab_size_base=11, vocab_divisor=4)
    count, width = hasher.row_count, 128
    weights = rand((count, width))
    scale = mx.array(0.5625, dtype=mx.bfloat16)
    tensors = {}
    if mode == "q4":
        q, s, bias = mx.quantize(weights, group_size=32, bits=4)
        tensors = dict(weight=q, scales=s, biases=bias)
        reference = mx.dequantize(q, s, bias, group_size=32, bits=4) * scale
    else:
        weights = (
            (weights * 25).astype(mx.int8)
            if mode == "int8"
            else weights.astype(mx.float16)
            if mode == "f16"
            else weights
        )
        tensors = {"weight": weights}
        reference = (weights.astype(mx.float32) * scale.astype(mx.float32)).astype(
            mx.bfloat16
        )
    for i, (start, stop) in enumerate(((0, 100), (100, count))):
        shard = {f"{PREFIX}.shards.{i}.{k}": v[start:stop] for k, v in tensors.items()}
        if i == 1:
            shard[f"{PREFIX}.weight_scale"] = scale
        path = tmp_path / f"part-{i}.safetensors"
        mx.save_safetensors(str(path), shard)
        with SafeTensorMMap(path) as mapped:
            name = f"{PREFIX}.shards.{i}.weight"
            tensor = mapped.tensor(name)
            assert tensor.shape == tensors["weight"][start:stop].shape
            assert (
                tensor.read(0, 2)
                == np.array(
                    tensors["weight"][start : start + 2].view(mx.uint16)
                    if mode == "bf16"
                    else tensors["weight"][start : start + 2]
                ).tobytes()
            )

    token_ids = np.arange(44, dtype=np.int64).reshape(2, 22)
    token_ids[0, [1, 6, 12]] = EOS
    rows, history = hasher.hash(token_ids)
    expected = reference[mx.array(rows)].reshape(2, 22, 2048)
    sidecar = tmp_path / "rows.sidecar"
    with DiskBackedShardedEmbedding(tmp_path, hasher=hasher) as disk:
        exact(disk.lookup_cpu(token_ids)[0], expected)
        with PrefillPLEPrefetcher(disk, token_ids, chunk_size=7) as prefetch:
            chunks = list(prefetch)
        assert [s for s, _, _ in chunks] == [
            slice(0, 7),
            slice(7, 14),
            slice(14, 21),
            slice(21, 22),
        ]
        exact(mx.concatenate([a for _, a, _ in chunks], axis=1), expected)
        np.testing.assert_array_equal(history, chunks[-1][-1])
        ids = np.array([count - 1, 0, 100, 99, 100])
        exact(bf16_from_bits(disk.lookup_rows_cpu(ids)), reference[mx.array(ids)])
        with pytest.raises(IndexError):
            disk.lookup_rows_cpu([count])
        with pytest.raises(TypeError):
            disk.prefetch_cpu(mx.array(token_ids))
        if mode == "q4":
            build_ple_sidecar(disk, sidecar, chunk_rows=37)
            assert disk.row_stride == 80
            assert sidecar.stat().st_size == len(disk._header()) + count * 80
            with DiskBackedShardedEmbedding(
                tmp_path, sidecar=sidecar, hasher=hasher
            ) as packed:
                exact(packed.lookup_cpu(token_ids)[0], expected)
                calls = []
                pread = packed._read_at

                def count_read(fd, start, length):
                    calls.append(length)
                    return pread(fd, start, length)

                monkeypatch.setattr(packed, "_read_at", count_read)
                np.testing.assert_array_equal(
                    disk.lookup_rows_cpu(ids), packed.lookup_rows_cpu(ids)
                )
                assert calls == [80]  # The other three rows are already cached.

                with DiskBackedShardedEmbedding(
                    tmp_path, sidecar=sidecar, hasher=hasher, use_mmap=False
                ) as resident_packed:
                    exact(resident_packed.lookup_cpu(token_ids)[0], expected)
    with DiskBackedShardedEmbedding(
        tmp_path, use_mmap=False, hasher=hasher
    ) as resident:
        exact(resident.lookup_cpu(token_ids)[0], expected)
    if mode == "q4":
        old_data = sidecar.read_bytes()
        corrupt = bytearray(old_data)
        corrupt[25] ^= 1  # Fingerprint, not a size check.
        sidecar.write_bytes(corrupt)
        with pytest.raises(ValueError, match="stale"):
            DiskBackedShardedEmbedding(tmp_path, sidecar=sidecar)
        sidecar.write_bytes(old_data)
        path = tmp_path / "part-0.safetensors"
        original = path.read_bytes()
        path.unlink()
        path.write_bytes(original)
        with pytest.raises(ValueError, match="stale"):
            DiskBackedShardedEmbedding(tmp_path, sidecar=sidecar)


def test_next_prefill_chunk_runs_before_current_chunk_is_consumed():
    started, release = Event(), Event()

    class ProbeEmbedding:
        def prefetch_cpu(self, tokens, history):
            if tokens[0, 0] == 4:
                started.set()
                assert release.wait(timeout=5)
            bits = np.zeros((*tokens.shape, 16), dtype=np.uint16)
            return bits, tokens[:, -2:].copy()

    with PrefillPLEPrefetcher(
        ProbeEmbedding(), np.arange(8).reshape(1, 8), chunk_size=4
    ) as prefetch:
        it = iter(prefetch)
        try:
            first, array, history = next(it)
            assert first == slice(0, 4)
            assert array.dtype == mx.bfloat16
            np.testing.assert_array_equal(history, [[2, 3]])
            assert started.wait(timeout=5)  # No call to next(it) was needed.
        finally:
            release.set()
        assert next(it)[0] == slice(4, 8)


@pytest.mark.parametrize("ram", [16, 24, 32, 48, 64, 128])
@pytest.mark.parametrize("profile", ["batch", "interactive"])
def test_ple_memory_policy(ram, profile):
    assert should_use_ple_mmap("auto", profile, ram) == (
        ram < 64 or profile == "interactive"
    )
    for override, expected in [
        (True, True),
        ("on", True),
        (False, False),
        ("off", False),
    ]:
        assert should_use_ple_mmap(override, profile, ram) is expected


@pytest.mark.parametrize("ram", [16, 24, 32, 36, 48, 64, 128])
def test_ple_nocache_policy(ram):
    assert should_use_ple_nocache("auto", ram) == (ram <= 36.0)
    for override, expected in [
        (True, True),
        ("on", True),
        (False, False),
        ("off", False),
    ]:
        assert should_use_ple_nocache(override, ram) is expected
    with pytest.raises(ValueError, match="ple_nocache"):
        should_use_ple_nocache("invalid", ram)


def test_ple_sidecar_and_shard_fcntl_flags(tmp_path, monkeypatch):
    """Verify mapped PLE disables F_RDAHEAD and enables F_NOCACHE when requested."""
    import fcntl
    import sys

    hasher = NGramHasher(vocab_size=64, ngram_size=3, heads_per_ngram=2, vocab_size_base=31, vocab_divisor=16)
    count = hasher.row_count
    w = mx.random.normal((count, 128)).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=32, bits=4)
    mx.save_safetensors(
        str(tmp_path / "part-0.safetensors"),
        {
            "layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": wq,
            "layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales": sc,
            "layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases": bi,
        },
    )
    sidecar = tmp_path / "rows.sidecar"
    with DiskBackedShardedEmbedding(tmp_path, hasher=hasher) as base_tbl:
        build_ple_sidecar(base_tbl, sidecar, chunk_rows=32)

    recorded: list[tuple[int, int, int]] = []
    real_fcntl = fcntl.fcntl

    def _spy_fcntl(fd, cmd, arg=0):
        recorded.append((int(fd), int(cmd), int(arg)))
        return real_fcntl(fd, cmd, arg)

    monkeypatch.setattr(fcntl, "fcntl", _spy_fcntl)
    with DiskBackedShardedEmbedding(
        tmp_path, sidecar=sidecar, hasher=hasher, use_mmap=True, nocache=True
    ) as tbl:
        side_fd = tbl._side_fd
        shard_fds = [f._fd for f in tbl._files]
        if sys.platform == "darwin":
            assert tbl.rdahead_disabled is True
            assert tbl.nocache_enabled is True
            assert (side_fd, 45, 0) in recorded
            assert (side_fd, 48, 1) in recorded
            for sfd in shard_fds:
                assert (sfd, 45, 0) in recorded
                assert (sfd, 48, 1) in recorded
        # Lookup remains bit-exact with F_NOCACHE enabled.
        toks = np.arange(12, dtype=np.int64).reshape(1, 12)
        bits_nc, _ = tbl.prefetch_cpu(toks)
    with DiskBackedShardedEmbedding(
        tmp_path, sidecar=sidecar, hasher=hasher, use_mmap=True, nocache=False
    ) as tbl_cached:
        bits_cached, _ = tbl_cached.prefetch_cpu(toks)
        if sys.platform == "darwin":
            assert tbl_cached.rdahead_disabled is True
            assert tbl_cached.nocache_enabled is False
    np.testing.assert_array_equal(bits_nc, bits_cached)


@pytest.mark.parametrize("t", [1, 7, 16, 33])
def test_dilated_depthwise_conv(t):
    if mx.default_device() != mx.gpu:
        pytest.skip("Metal path needs a GPU")
    x = rand((2, 9 + t, 8192))
    w = rand((8192, 4, 1))
    ref = mx.conv1d(x, w, dilation=3, groups=8192)
    exact(dilated_depthwise_conv1d(x, w), ref)
    exact(
        mx.concatenate(
            [dilated_depthwise_conv1d(x[:, i : i + 10], w) for i in range(t)], axis=1
        ),
        ref,
    )


def test_ple_layer_slots_rollback_and_pack():
    layer = Qwen4PLELayer(32)
    layer.apply(lambda w: w.astype(mx.bfloat16))
    # Dyadic projections isolate the PLE math from GEMM/GEMV reduction order.
    layer.key_proj.weight = mx.round(layer.key_proj.weight * 32) / 32
    layer.value_proj.weight = mx.round(layer.value_proj.weight * 32) / 32
    x, table = rand((2, 16, 128)), mx.round(rand((2, 16, 32)) * 16) / 16
    mask = (
        mx.arange(16, dtype=mx.int32)[None] >= mx.array([3, 0], dtype=mx.int32)[:, None]
    )
    prefill = layer(x, table, mask=mask)
    q = layer.norm_query(x).reshape(2, 16, 4, 32)
    k = layer.norm_key(layer.key_proj(table)).reshape(q.shape)
    g = mx.sum(q * k, axis=-1, keepdims=True) / math.sqrt(32)
    g = mx.sign(g) * mx.sqrt(mx.maximum(mx.abs(g), 1e-6))
    gated = (mx.sigmoid(g) * layer.value_proj(table)[..., None, :]).reshape(x.shape)
    normed = mx.where(mask[..., None], layer.norm_conv(gated), 0)
    window = mx.concatenate([mx.zeros((2, 9, 128), dtype=x.dtype), normed], axis=1)
    expected = mx.where(mask[..., None], gated, 0) + nn.silu(
        mx.conv1d(window, layer.conv1d.weight, dilation=3, groups=128)
    )
    exact(prefill, expected)
    layer.pack()
    exact(layer(x, table, mask=mask), prefill)
    state = PLEState(3, 128)
    slots = [2, 0]
    outputs = []
    for t in range(16):
        if t == 5:
            saved = state.snapshot()
            trial = layer(
                x[:, t : t + 3],
                table[:, t : t + 3],
                state,
                mask[:, t : t + 3],
                slot_ids=slots,
            )
            mx.eval(trial, state.conv)
            state.prev_tokens[2] = [42, 111]
            state.restore(saved)
            assert state.prev_tokens[2].tolist() == [EOS, EOS]
        outputs.append(
            layer(
                x[:, t : t + 1],
                table[:, t : t + 1],
                state,
                mask[:, t : t + 1],
                slot_ids=slots,
            )
        )
    exact(mx.concatenate(outputs, axis=1), prefill)
    exact(state.conv[1], mx.zeros((9, 128), dtype=x.dtype))
    exact(state.conv[mx.array(slots)], normed[:, -9:])


def test_ple_prefix_tree_snapshot_moves_between_slots():
    state = PLEState(2, 32)
    state.conv[1] = rand((9, 32))
    state.prev_tokens[1] = [10, 20]
    snapshot = state.snapshot(slot_ids=[1])
    tree = PrefixTree(chunk_tokens=4, byte_budget=10000)
    tokens = [7, 8, 10, 20]
    chunk = np.zeros((4, 16), dtype=np.float32)
    key = tree.insert(parent=None, tokens=tokens, depth=1, chunk=chunk)
    assert key is not None
    assert tree.attach_snapshot(key, snapshot)
    assert tree.bytes_held == snapshot.nbytes + chunk.nbytes
    other = PLEState(2, 32)
    other.restore(tree.match(tokens).snapshot, slot_ids=[0])
    exact(other.conv[0], state.conv[1])
    np.testing.assert_array_equal(other.prev_tokens, [[10, 20], [EOS, EOS]])


@pytest.mark.parametrize("head_dim", [128, 256])
def test_interleaved_partial_rope(head_dim):
    rotary_dim = head_dim // 4
    rot = Qwen4RotaryEmbedding(rotary_dim)
    rng = np.random.default_rng(74)
    x = mx.array(rng.normal(size=(2, 3, 12, head_dim)), dtype=mx.bfloat16)
    one = mx.arange(150, 162, dtype=mx.int32)
    two = mx.broadcast_to(one[None], (2, 12))
    three = mx.stack([two, two + 12, two - 13])
    exact(rot(x, one), rot(x, two))
    exact(rot(x, one), rot(x, mx.stack([two] * 3)))
    x32 = np.asarray(x.astype(mx.float32))
    for pos in (two, three):
        half = rotary_dim // 2
        f = np.arange(half)
        if pos.ndim == 3:
            axes = np.where(
                (f % 3 == 1) & (f < 33), 1, np.where((f % 3 == 2) & (f < 30), 2, 0)
            )
            values = np.asarray(pos)[axes].transpose(1, 2, 0)
        else:
            values = np.asarray(pos)[..., None]
        angles = values[:, None].astype(np.float32) * (
            1.0 / np.power(np.float32(1e7), f.astype(np.float32) / half)
        )
        first, second = x32[..., :half], x32[..., half:rotary_dim]
        want = np.concatenate(
            [
                first * np.cos(angles) - second * np.sin(angles),
                second * np.cos(angles) + first * np.sin(angles),
            ],
            axis=-1,
        )
        # NumPy and Metal trig implementations need not round the same FP32 ulp.
        np.testing.assert_allclose(
            np.asarray(rot(x, pos)[..., :rotary_dim].astype(mx.float32)),
            want,
            rtol=0.004,
            atol=3e-5,
        )
        exact(rot(x, pos)[..., rotary_dim:], x[..., rotary_dim:])


def toy_attention():
    layer = Qwen4SparseAttention(
        64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        index_heads=2,
        index_head_dim=16,
        block_topk=4,
        gather_chunk_size=7,
    )
    layer.apply(lambda w: w.astype(mx.bfloat16))
    return layer


def qsa_reference(layer, x, pad=0, mask=None):
    b, t, _ = x.shape
    pos = mx.broadcast_to(
        mx.maximum(mx.arange(t, dtype=mx.int32) - pad, 0)[None], (b, t)
    )
    q, gate = mx.split(layer.q_proj(x).reshape(b, t, layer.n_heads, -1), 2, axis=-1)
    q = layer.rotary_emb(layer.q_norm(q).transpose(0, 2, 1, 3), pos)
    k = layer.k_norm(layer.k_proj(x).reshape(b, t, layer.n_kv_heads, layer.head_dim))
    k = layer.rotary_emb(k.transpose(0, 2, 1, 3), pos)
    v = (
        layer.v_proj(x)
        .reshape(b, t, layer.n_kv_heads, layer.head_dim)
        .transpose(0, 2, 1, 3)
    )
    idx = layer.indexer
    iq, ik = idx.unpack(idx.index_qk_proj(x))
    iq = idx.rotary_emb(idx.q_layernorm(iq).transpose(0, 2, 1, 3), pos)
    ratio = idx.compress_ratio
    complete = (t - pad) // ratio
    pool = mx.mean(
        ik[:, pad : pad + complete * ratio]
        .astype(mx.float32)
        .reshape(b, complete, ratio, idx.head_dim),
        axis=2,
    ).astype(x.dtype)
    pool = idx.rotary_emb(
        idx.k_layernorm(pool)[:, None], pos[:, pad : pad + complete * ratio : ratio]
    )
    scores = mx.sum(
        mx.maximum(iq.astype(mx.float32) @ pool.astype(mx.float32).swapaxes(-1, -2), 0),
        axis=1,
    ) / math.sqrt(idx.head_dim)
    selected = np.zeros((b, t, t), dtype=np.bool_)
    for i in range(pad, t):
        count = (i + 1 - pad) // ratio
        if count <= idx.block_topk:
            selected[:, i, pad : i + 1] = True
        else:
            causal = mx.where(
                mx.arange(complete, dtype=mx.int32) < count, scores[:, i], -mx.inf
            )
            choices = np.asarray(
                mx.argpartition(causal, kth=-idx.block_topk)[..., -idx.block_topk :]
            )
            for r in range(b):
                for block in choices[r]:
                    selected[r, i, pad + block * ratio : pad + (block + 1) * ratio] = (
                        True
                    )
            selected[:, i, pad + count * ratio : i + 1] = True
    selected = mx.array(selected, dtype=mx.bool_)[:, None]
    if mask is not None:
        selected = selected & mask
    out = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=layer.scale, mask=selected
    )
    out = mx.where(mx.any(selected, axis=-1, keepdims=True), out, 0)
    out = out.transpose(0, 2, 1, 3).reshape(b, t, -1)
    return layer.o_proj(out * mx.sigmoid(gate.reshape(b, t, -1))), selected


@pytest.mark.parametrize("length", [12, 16, 19, 20, 40])
@pytest.mark.parametrize("quantized", [False, True])
def test_qsa_dense_sparse_mask_and_pack(length, quantized):
    layer = toy_attention()
    if quantized:
        nn.quantize(layer, group_size=32, bits=4)
    x = rand((2, length, 64))
    unpacked = layer(x)
    ref, mask = qsa_reference(layer, x)
    np.testing.assert_allclose(
        np.asarray(unpacked.astype(mx.float32)),
        np.asarray(ref.astype(mx.float32)),
        rtol=0.04,
        atol=0.002,
    )
    if length >= 20:
        exact(layer.indexer(x).build_mask(), mask)
    else:
        assert layer.indexer(x) is None
    layer.pack()
    assert sum(g.num_gemms for g in layer._packed) == 1
    exact(layer(x), unpacked)


def test_qsa_cache_trim_reappend_and_slot_padding():
    layer = toy_attention().pack()
    x = rand((2, 40, 64))
    cache = BatchQSAKVCache(3, 60, 2, 32, 16, left_padding=[3, 0, 1])
    # Check against a dense full-context mask, even when padding shifts block boundaries.
    pad_mask = (mx.arange(40, dtype=mx.int32)[None, None, None] % 5) != 4
    prefill = layer(x, mask=pad_mask, cache=cache, slot_ids=[0, 2])
    for i, pad in enumerate((3, 1)):
        ref, _ = qsa_reference(layer, x[i : i + 1], pad, pad_mask)
        np.testing.assert_allclose(
            np.asarray(prefill[i : i + 1].astype(mx.float32)),
            np.asarray(ref.astype(mx.float32)),
            rtol=0.04,
            atol=0.002,
        )

    clean = QSAKVCache(60, 2, 32, 16)
    layer(x[:1, :25], cache=clean)
    expected = layer(x[:1, 25:32], cache=clean)
    trial = QSAKVCache(60, 2, 32, 16)
    layer(x[:1, :25], cache=trial)
    layer(rand((1, 7, 64)), cache=trial)
    mx.eval(trial.k_buf, trial.pooled_keys)
    assert trial.offset == 32 and trial.complete_counts == (8,)
    assert trial.trim(7) == 7
    assert trial.offset == 25 and trial.complete_counts == (6,)
    actual = layer(x[:1, 25:32], cache=trial)
    exact(actual, expected)
    exact(trial.index_keys[:, :32], clean.index_keys[:, :32])
    exact(trial.pooled_keys[:, :8], clean.pooled_keys[:, :8])

    buffer = cache.k_buf
    pool = cache.pooled_keys[0, :9]
    assert cache.offset == (40, 0, 40) and cache.complete_counts == (9, 0, 9)
    assert cache.trim(3, slot_ids=[0]) == (3,)
    active = layer(x[:, 37:38], cache=cache, slot_ids=[0, 2], active_mask=[True, False])
    exact(active[1], mx.zeros((1, 64), dtype=active.dtype))
    assert cache.offset == (38, 0, 40) and cache.k_buf is buffer
    exact(cache.pooled_keys[0, :8], pool[:8])


def test_qsa_q8_consumes_packed_banks():
    layer = toy_attention()
    cache = QSAKVCache(44, 2, 32, 16, kv_mode="q8", group_size=32)
    dense = QSAKVCache(44, 2, 32, 16)
    prompt = rand((1, 40, 64))
    for start, stop in ((0, 12), (12, 40)):
        output = layer(prompt[:, start:stop], cache=cache)
        want = layer(prompt[:, start:stop], cache=dense)
        delta = np.asarray((output - want).astype(mx.float32))
        assert np.max(np.abs(delta)) < 0.012
    assert cache.k_buf[0].shape == (1, 44, 2, 8)
    exact(cache.pooled_keys[:, :10], dense.pooled_keys[:, :10])


def test_qsa_single_token_scatter_does_not_allocate_a_second_bank():
    if mx.default_device() != mx.gpu:
        pytest.skip("device allocation check needs Metal")
    cache = BatchQSAKVCache(4, 8192)
    k = rand((3, 1, 2, 256))
    index = rand((3, 1, 128))

    def append_and_eval():
        cache.append(k, k, index, slot_ids=[0, 3, 2])
        mx.eval(
            cache.k_buf,
            cache.v_buf,
            cache.index_keys,
            cache.pooled_keys,
            cache._positions,
        )

    append_and_eval()
    append_and_eval()
    for _ in range(2):  # Includes completing a four-token pooled block.
        mx.reset_peak_memory()
        baseline = mx.get_active_memory()
        append_and_eval()
        assert mx.get_peak_memory() - baseline < cache.k_buf.nbytes // 4
    assert cache.complete_counts == (1, 0, 1, 1)


def test_qsa_default_heads_and_shared_rotary_dims():
    layer = Qwen4SparseAttention()
    assert layer.n_heads == 16
    assert layer.rotary_emb.dims == 64
    assert layer.indexer.rotary_emb is layer.rotary_emb
    assert layer.indexer.rotary_emb.dims == 64
    custom = Qwen4SparseAttention(index_rotary_dims=32)
    assert custom.indexer.rotary_emb.dims == 32


@pytest.mark.parametrize(
    "key_fmt",
    [
        "language_model.model." + PREFIX + ".shards.{i}.weight",
        "model.language_model." + PREFIX + ".shard_{i}.weight",
    ],
)
def test_disk_embedding_resolves_checkpoint_prefixes_and_closes_non_ple_shards(
    tmp_path, key_fmt
):
    weights = rand((16, 32))
    mx.save_safetensors(
        str(tmp_path / "backbone.safetensors"), {"other.weight": rand((4, 4))}
    )
    mx.save_safetensors(
        str(tmp_path / "ple.safetensors"),
        {key_fmt.format(i=0): weights[:8], key_fmt.format(i=1): weights[8:]},
    )
    with DiskBackedShardedEmbedding(tmp_path) as disk:
        assert len(disk._files) == 1
        assert disk.row_count == 16 and disk.row_width == 32
        exact(
            bf16_from_bits(disk.lookup_rows_cpu([0, 7, 8, 15])),
            weights[mx.array([0, 7, 8, 15])],
        )


def test_cached_checkpoint_ngram_hasher_parity():
    from fast_qwen4.paths import resolve_paths

    try:
        model_dir = resolve_paths().resolve_model_dir(local_files_only=True)
    except FileNotFoundError:
        pytest.skip("Qwen4 snapshot not cached locally")
    hasher = NGramHasher()
    found = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        with SafeTensorMMap(shard, use_mmap=False) as mapped:
            for suffix in (
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
            ):
                key = f"language_model.model.layers.1.ple.ple_embedding.{suffix}"
                if key in mapped.tensors:
                    info = mapped.tensors[key]
                    assert info["dtype"] == "I64"
                    lo, hi = info["data_offsets"]
                    found[suffix] = np.frombuffer(
                        mapped.read(mapped.data_offset + lo, hi - lo), dtype="<i8"
                    )
    assert set(found) == {
        "layer_multipliers",
        "ngram_heads_vocab_sizes",
        "ngram_heads_offsets",
    }
    np.testing.assert_array_equal(hasher.layer_multipliers, found["layer_multipliers"])
    np.testing.assert_array_equal(hasher.moduli, found["ngram_heads_vocab_sizes"])
    np.testing.assert_array_equal(hasher.offsets, found["ngram_heads_offsets"])
    with DiskBackedShardedEmbedding(model_dir, hasher=hasher) as disk:
        assert len(disk._shards) == 128
        assert disk.row_count == hasher.row_count
        assert disk.row_width == 128
        assert disk.row_stride == 80
        bits, next_hist = disk.prefetch_cpu(np.array([[10, 20, 30]], dtype=np.int64))
        assert bits.shape == (1, 3, 2048)
        assert bits.dtype == np.uint16
        assert next_hist.tolist() == [[20, 30]]


def test_fused_decode_and_prefill_kernels_bit_exact():
    from fast_qwen4 import _decode_kernels as b1
    from fast_qwen4.hc import _hc_read, hc_write
    from fast_qwen4.qsa import QSASelection, Qwen4RotaryEmbedding

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required for fused BF16 epilogue kernels")

    mx.random.seed(123)
    norm = Qwen4RMSNorm(8192, group_size=2048, eps=1e-6)
    norm.weight = rand((8192,))
    h = rand((1, 4, 8192))
    exact(b1.hc_norm(h, norm), norm(h))

    up = rand((1, 4, 8192))
    exact(b1.hc_read_prefill(up, h), _hc_read(up, h, 4, 2048))

    branch = rand((1, 4, 2048))
    gates = rand((1, 4, 4))
    w_ref = hc_write(h, branch, gates)
    w_got, n_got = b1.hc_write_norm(h, branch, gates, norm)
    exact(w_got, w_ref)
    exact(n_got, norm(w_ref))

    experts = rand((4, 8, 2048))
    scores = mx.softmax(rand((4, 8)), axis=-1, precise=True).astype(mx.bfloat16)
    shared = rand((4, 2048))
    sh_gate = mx.sigmoid(rand((4, 1)))
    order = mx.argsort(mx.random.randint(0, 256, (32,)))
    inv_order = mx.argsort(order).astype(mx.uint32)
    exp_sorted = experts.reshape(32, 2048)[order][:, None, :]
    moe_ref = (
        (experts * scores[..., None]).sum(axis=-2) + shared * sh_gate
    ).reshape(1, 4, 2048)
    mw_ref = hc_write(h, moe_ref, gates)
    mw_got, mn_got = b1.moe_write_norm_prefill(
        h, exp_sorted, inv_order, scores, shared, sh_gate, gates, norm
    )
    exact(mw_got, mw_ref)
    exact(mn_got, norm(mw_ref))
    mw_only, mn_none = b1.moe_write_norm_prefill(
        h, exp_sorted, inv_order, scores, shared, sh_gate, gates, None
    )
    assert mn_none is None
    exact(mw_only, mw_ref)

    q_gate = rand((1, 3, 16 * 512))
    k_raw = rand((1, 3, 2 * 256))
    q_norm = Qwen4RMSNorm(256, eps=1e-6)
    k_norm = Qwen4RMSNorm(256, eps=1e-6)
    q_norm.weight = rand((256,))
    k_norm.weight = rand((256,))
    rope = Qwen4RotaryEmbedding(64)
    pos = mx.array([[5, 6, 7]], dtype=mx.int32)
    q_got, g_got, k_got = b1.qsa_prep_b1(
        q_gate, k_raw, q_norm.scale, k_norm.scale, rope.inv_freq, pos[0], 1e-6
    )
    q_raw, g_ref = mx.split(q_gate.reshape(1, 3, 16, 512), 2, axis=-1)
    q_ref = rope(q_norm(q_raw).transpose(0, 2, 1, 3), pos)
    k_ref = rope(k_norm(k_raw.reshape(1, 3, 2, 256)).transpose(0, 2, 1, 3), pos).transpose(
        0, 2, 1, 3
    )
    exact(q_got, q_ref)
    exact(g_got, g_ref.reshape(1, 3, 4096))
    exact(k_got, k_ref)

    attn_out = rand((1, 3, 4096))
    exact(b1.qsa_gate_b1(attn_out, g_got), attn_out * mx.sigmoid(g_got))

    sel = QSASelection(
        blocks=mx.array([[[0, 2, -1, 1], [3, 0, 1, -1]]], dtype=mx.int32),
        complete=mx.array([[4, 5]], dtype=mx.int32),
        ends=mx.array([[18, 22]], dtype=mx.int32),
        padding=mx.array([1], dtype=mx.int32),
        ratio=4,
        key_len=24,
    )
    mask_got = b1.qsa_build_mask(
        sel.blocks, sel.complete, sel.ends, sel.padding, sel.key_len, sel.ratio
    )
    indices, valid = sel.indices()
    safe = mx.where(valid, indices, sel.key_len)
    dense = mx.zeros((*indices.shape[:2], sel.key_len + 1), dtype=mx.bool_)
    mask_ref = mx.put_along_axis(dense, safe, valid, axis=-1)[..., : sel.key_len][
        :, None
    ]
    exact(mask_got, mask_ref)
