"""Synthetic Qwen4 parity and lifecycle checks. No real weights are opened."""

from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_shared.gdn_kernels import (
    dequantize_gdn_state,
    fused_swiglu,
    quantize_gdn_state_blk32,
)
from fast_qwen4 import (
    DeltaSlotCache,
    FastQwen4Engine,
    Qwen4Config,
    Qwen4GatedDeltaNet,
    Qwen4LanguageModel,
    Qwen4MemoryLimits,
    Qwen4MTPModule,
    Qwen4SparseMoeBlock,
    Qwen4Tokenizer,
    load_qwen4_model,
)
from fast_qwen4 import engine as engine_module
from fast_qwen4._checkpoint import _expert_layout, _fill
from fast_qwen4._head import HeadRows, _argmax_bf16_single_pass, restore_fp8
from fast_qwen4.engine import _is_repeat_abort
from fast_qwen4.grammar import Qwen4GrammarHelper, WhitespaceGuardedMatcher
from fast_qwen4.paths import resolve_paths
from fast_qwen4.ple import (
    DiskBackedShardedEmbedding,
    NGramHasher,
    SafeTensorMMap,
    build_ple_sidecar,
)

from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(11)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


@pytest.fixture
def cfg():
    return Qwen4Config(
        hidden_size=32,
        vocab_size=192,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )


def rand(shape, dtype=mx.bfloat16):
    return mx.random.normal(shape, dtype=dtype)


def closish(a, b, atol=0, rtol=0):
    np.testing.assert_allclose(
        np.asarray(a.astype(mx.float32)),
        np.asarray(b.astype(mx.float32)),
        atol=atol,
        rtol=rtol,
    )


def test_config_parsing_and_cached_metadata(cfg):
    assert Qwen4Config.from_dict(asdict(cfg)) == cfg
    nested = Qwen4Config.from_dict({"hidden_size": 7, "text_config": asdict(cfg)})
    assert nested == cfg
    assert (
        Qwen4Config.from_dict({"rope_theta": 123}).rope_parameters["rope_theta"] == 123
    )
    default = Qwen4Config()
    assert (default.hidden_size, default.num_experts, default.hc_count) == (
        2048,
        256,
        4,
    )
    assert default.layer_types.count("full_attention") == 10
    assert default.ple_layer_ids == [2]
    try:
        directory = resolve_paths().resolve_model_dir(local_files_only=True)
    except FileNotFoundError:
        return
    real = Qwen4Config.from_model_dir(directory)
    keys = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for attr in (
        "layer_types",
        "hidden_size",
        "num_experts",
        "rope_parameters",
        "vocab_size",
        "ple_layer_ids",
        "indexer_budget",
        "output_gate_type",
    ):
        assert getattr(default, attr) == getattr(real, attr)
    assert any(key.startswith("mtp.fc_hidden.") for key in keys)
    assert any(key.endswith("switch_mlp.gate_proj.scales") for key in keys)


@pytest.mark.parametrize("mode", ["fp32", "bf16", "int8_blk32", "int8_ef4"])
def test_gdn_reference_and_storage(cfg, mode):
    layer = Qwen4GatedDeltaNet(cfg, layer_idx=1)
    layer.apply(lambda w: w.astype(mx.bfloat16))
    layer.norm.weight = mx.linspace(0.5, 1.5, layer.dv).astype(mx.bfloat16)
    layer.A_log = mx.array([-0.3, 0.15])
    layer.dt_bias = mx.array([0.2, -0.1])
    layer.pack()
    assert len(layer._packed) == 1 and layer._packed[0].num_gemms == 1
    cache = DeltaSlotCache(mode)
    tail = mx.zeros((1, 3, layer.channels), dtype=mx.bfloat16)
    state = mx.zeros((1, layer.hv, layer.dv, layer.dk))
    for length in (3, 1, 1):
        x = rand((1, length, cfg.hidden_size))
        p = {name: linear(x) for name, linear in layer._projections()}
        conv_input = mx.concatenate((tail, p["qkv"]), axis=1)
        tail = conv_input[:, -3:]
        raw = nn.silu(layer.conv1d(conv_input))
        q, k, v = mx.split(raw, [32, 64], axis=-1)
        q = q.reshape(1, length, 1, 32)
        k = k.reshape(q.shape)
        q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
        q = q * 32**-0.5
        k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
        q = mx.repeat(q, layer.hv, axis=2).astype(mx.float32)
        k = mx.repeat(k, layer.hv, axis=2).astype(mx.float32)
        v = v.reshape(1, length, layer.hv, layer.dv).astype(mx.float32)
        g = mx.exp(
            -mx.exp(layer.A_log)
            * nn.softplus(p["a"] + layer.dt_bias.astype(p["a"].dtype)).astype(
                mx.float32
            )
        )
        beta = mx.sigmoid(p["b"]).astype(mx.float32)
        ys = []
        for t in range(length):
            state = state * g[:, t, :, None, None]
            delta = (v[:, t] - mx.sum(state * k[:, t, :, None, :], axis=-1)) * beta[
                :, t, :, None
            ]
            state = state + delta[..., None] * k[:, t, :, None, :]
            ys.append(mx.sum(state * q[:, t, :, None, :], axis=-1))
        y = mx.stack(ys, axis=1).astype(mx.bfloat16)
        z = p["z"].reshape(y.shape).astype(mx.float32)
        normed = mx.fast.rms_norm(y, layer.norm.weight, cfg.rms_norm_eps)
        expected = layer.out_proj(
            (normed.astype(mx.float32) * mx.sigmoid(z))
            .astype(mx.bfloat16)
            .reshape(1, length, -1)
        )
        actual = layer(x, cache)
        closish(actual, expected, atol=5e-5, rtol=0.009)
        closish(cache.conv_state, tail)
        if mode.startswith("int8"):
            assert cache.rec_state[0].dtype == mx.int8
            if mode == "int8_blk32":
                expected_storage = dequantize_gdn_state(quantize_gdn_state_blk32(state))
                closish(
                    dequantize_gdn_state(cache.rec_state), expected_storage, atol=3e-4
                )
            state = dequantize_gdn_state(cache.rec_state)
        else:
            assert cache.rec_state.dtype == (
                mx.bfloat16 if mode == "bf16" else mx.float32
            )
            closish(cache.rec_state, state.astype(cache.rec_state.dtype), atol=3e-4)
            state = cache.rec_state.astype(mx.float32)
    assert Qwen4GatedDeltaNet(cfg, layer_idx=0).state_mode(mode) == "fp32"


@pytest.mark.parametrize("bits", [None, 4])
def test_switch_glu_packing_and_router(cfg, bits):
    # Check the real expert count without real checkpoint dimensions.
    cfg = replace(cfg, num_experts=256, num_experts_per_tok=8)
    assert Qwen4SparseMoeBlock(cfg).fp32_router is False
    layer = Qwen4SparseMoeBlock(cfg, fp32_router=False)
    layer.apply(lambda w: w.astype(mx.bfloat16))
    weight = {
        f"mlp.{k}": v
        for k, v in tree_flatten(layer.parameters())
        if not k.startswith("switch_mlp.")
    }
    separate = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        w = rand((cfg.num_experts, 32, 32)) * 0.2
        fields = (
            {"weight": w}
            if bits is None
            else dict(
                zip(
                    ("weight", "scales", "biases"),
                    mx.quantize(w, group_size=32, bits=bits),
                )
            )
        )
        separate[proj] = fields
        weight.update({f"mlp.switch_mlp.{proj}.{k}": v for k, v in fields.items()})
    names = {key: key for key in weight}
    _expert_layout(cfg, weight, names)
    assert not any(".switch_mlp.gate_proj." in key for key in weight)
    _fill(cfg, layer, weight, names, "mlp.")
    assert not weight
    layer.pack()
    assert layer.shared_expert._packed[0].num_gemms == 1
    for n_tokens in (2, 9):
        x = rand((n_tokens, 32))
        inds, scores = layer.route(x)
        assert scores.dtype == mx.bfloat16
        e = []

        def project(proj, x, expert):
            params = separate[proj]
            if bits is None:
                return x @ params["weight"][expert].T
            return mx.quantized_matmul(
                x,
                params["weight"][expert],
                params["scales"][expert],
                params["biases"][expert],
                group_size=32,
                bits=bits,
            )

        for i in range(x.shape[0]):
            outputs = []
            for j in inds[i].tolist():
                g = project("gate_proj", x[i], j)
                u = project("up_proj", x[i], j)
                outputs.append(project("down_proj", nn.silu(g) * u, j))
            e.append((mx.stack(outputs) * scores[i, :, None]).sum(axis=0))
        shared = layer.shared_expert
        expected = mx.stack(e) + shared.down_proj(
            nn.silu(shared.gate_proj(x)) * shared.up_proj(x)
        ) * mx.sigmoid(layer.shared_expert_gate(x))
        closish(layer(x), expected)
    layer.fp32_router = True
    ids32, scores32 = layer.route(x)
    x_f32 = x.astype(mx.float32)
    w_f32_t = layer.gate.weight.astype(mx.float32).T
    logits_row_f32 = mx.concatenate(
        [x_f32[j : j + 1] @ w_f32_t for j in range(int(x_f32.shape[0]))], axis=0
    )
    probs = mx.softmax(
        logits_row_f32,
        axis=-1,
        precise=True,
    )
    selected = mx.take_along_axis(probs, ids32, axis=-1)
    assert scores32.dtype == mx.float32
    closish(scores32, selected / selected.sum(axis=-1, keepdims=True), atol=2e-8)


def test_mtp_fusion_uses_global_norm_and_returns_streams(cfg):
    mtp = Qwen4MTPModule(cfg)
    assert not mtp.layers[0].is_linear and mtp.layers[0].ple is None
    assert mtp.pre_fc_norm_hidden.group_size is None
    h = rand((1, 4, 4, 32), mx.float32) * mx.array([1, 2, 5, 9])[None, None, :, None]
    emb = rand((1, 4, 32), mx.float32)
    flat = h.reshape(1, 4, -1)
    expected_h = flat * mx.rsqrt(
        mx.mean(flat * flat, axis=-1, keepdims=True) + cfg.rms_norm_eps
    )
    proj = mtp.fc_hidden(expected_h.reshape(h.shape))
    expected = (
        proj + mtp.fc_embedding(mtp.pre_fc_norm_embedding(emb))[..., None, :]
    ).reshape(flat.shape)
    closish(mtp.fuse_inputs(emb, h), expected, atol=3e-7)
    mixed, streams = mtp(emb, flat, cache=mtp.make_cache(8, dtype=mx.float32))
    assert mixed.shape == emb.shape and streams.shape == flat.shape
    closish(streams, mtp.layers[0](mtp.fuse_inputs(emb, flat)), atol=2e-6)
    closish(mixed, mtp.hyper_connection_mixer(streams))


def _save_fixture(directory, cfg, *, quantized=False):
    from fast_qwen4 import _checkpoint

    model = Qwen4LanguageModel(cfg, load_mtp=True)
    model.apply(lambda w: w.astype(mx.bfloat16))
    model.lm_head.weight = rand((cfg.vocab_size, cfg.hidden_size))
    model.layers[0].mlp.switch_mlp.gate_up_proj.weight = rand((4, 64, 32)) * 0.1
    model.layers[0].mlp.switch_mlp.down_proj.weight = rand((4, 32, 32)) * 0.1
    quant = {}
    if quantized:
        model.embed_tokens = model.embed_tokens.to_quantized(group_size=32, bits=4)
        router = model.layers[0].mlp.shared_expert_gate
        model.layers[0].mlp.shared_expert_gate = router.to_quantized(
            group_size=32, bits=8
        )
        quant = {
            "group_size": 32,
            "bits": 4,
            "language_model.model.layers.0.mlp.shared_expert_gate": {"bits": 8},
        }
    data = asdict(cfg)
    data["quantization"] = quant
    (directory / "config.json").write_text(
        json.dumps({"text_config": data, "quantization": quant})
    )
    params = dict(tree_flatten(model.parameters()))
    # Represent pre-concatenated experts in the upstream bare-key layout.
    for name in list(params):
        if ".switch_mlp." in name:
            key = name.replace(".switch_mlp.", ".experts.").removesuffix(".weight")
            params[key] = params.pop(name)
    # Store a PyTorch-layout depthwise convolution.
    params["layers.0.linear_attn.conv1d.weight"] = params[
        "layers.0.linear_attn.conv1d.weight"
    ].swapaxes(1, 2)
    if quantized:
        w = params.pop("lm_head.weight")
        params.update(
            {
                f"lm_head.{n}": p
                for n, p in zip(
                    ("weight", "scales", "biases"),
                    mx.quantize(w, group_size=32, bits=4),
                )
            }
        )
        model.lm_head = HeadRows(
            params["lm_head.weight"],
            params["lm_head.scales"],
            params["lm_head.biases"],
            spec={"group_size": 32, "bits": 4, "mode": "affine"},
        )
    parts = ({}, {}, {})
    index = {}
    for i, (key, arr) in enumerate(sorted(params.items())):
        root = (
            "model.language_model."
            if key.startswith(("mtp.", "lm_head."))
            else "language_model.model."
        )
        parts[2 if key.startswith("mtp.") else i % 2][root + key] = arr
    for i, tensors in enumerate(parts):
        name = f"text-{i}.safetensors"
        mx.save_safetensors(str(directory / name), tensors)
        index.update(dict.fromkeys(tensors, name))
    # Neither skipped tensor is readable through mx.load.
    index["visual.unreadable"] = "unused-vision.safetensors"
    if cfg.ple_layer_ids:
        index[
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0"
        ] = "external.safetensors"
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    assert (
        _checkpoint._canonical("model.language_model.model.layers.1.w") == "layers.1.w"
    )
    return model


@pytest.mark.parametrize("quantized", [False, True])
def test_streamed_filtering_remap_cold_head_and_mtp(
    tmp_path, monkeypatch, cfg, quantized
):
    cfg = replace(
        cfg,
        ple_layer_ids=[2],
        ple_embed_dim=32,
        heads_per_ngram=1,
        ngram_vocab_size_base=11,
        make_ngram_vocab_size_divisible_by=1,
    )
    reference = _save_fixture(tmp_path, cfg, quantized=quantized)
    source = tmp_path / "ple"
    source.mkdir()
    hasher = NGramHasher(
        vocab_size=cfg.vocab_size,
        heads_per_ngram=1,
        vocab_size_base=11,
        vocab_divisor=1,
        eos_token_id=0,
    )
    ple_key = "layers.1.ple.ple_embedding.ngram_embedding.shards.0."
    vals = rand((hasher.row_count, 16))
    mx.save_safetensors(str(source / "table.safetensors"), {ple_key + "weight": vals})
    loads, clears, reads = [], [], []
    real_load, real_clear = mx.load, mx.clear_cache
    tensor_read = SafeTensorMMap.read

    def read(file, offset, size):
        if offset >= getattr(file, "data_offset", file.size):
            reads.append(file.path.name)
        return tensor_read(file, offset, size)

    def load(path):
        loads.append(path)
        return real_load(path)

    def clear():
        clears.append(len(loads))
        real_clear()

    monkeypatch.setattr(mx, "load", load)
    monkeypatch.setattr(mx, "clear_cache", clear)
    monkeypatch.setattr(SafeTensorMMap, "read", read)
    model = load_qwen4_model(
        tmp_path, ple_path=source, active_vocab_size=159, sample_indices=[11, 7, 10]
    )
    assert clears == [1, 2] and len(loads) == 2
    assert model.mtp is None and model.ple_embeddings[1].use_mmap
    assert model._cold_lm_head.wired_bytes == 0 and model.lm_head.size == 3
    assert not reads
    x = rand((32,))
    closish(model.lm_head(x), reference.lm_head(x)[mx.array([11, 7, 10])])
    closish(
        model.lm_head_slice(x, [100, 1, 100]),
        reference.lm_head(x)[mx.array([100, 1, 100])],
    )
    closish(model.compute_full_logits_1d(x), reference.lm_head(x)[:159])
    ids = np.array([[1, 2, 0, 9, 4]], dtype=np.int32)
    embeds, _ = model.ple_embeddings[1].lookup_cpu(ids)
    closish(embeds, vals[mx.array(hasher.hash(ids)[0])].reshape(1, 5, 32))
    cache = model.make_cache(5)
    incremental = [
        model.forward_hidden(
            mx.array(ids[:, i : i + 1]), cache, host_token_ids=ids[:, i : i + 1]
        )
        for i in range(ids.shape[1])
    ]
    whole = model.forward_hidden(
        mx.array(ids), host_token_ids=ids, ple_embeds_override={1: embeds}
    )
    closish(mx.concatenate(incremental, axis=1), whole, atol=0.016)
    tok = SimpleNamespace(eos_token_id=0, endoftext_id=1)
    with FastQwen4Engine(model=model, tokenizer=tok, prefill_chunk_size=2) as engine:
        cache = model.make_cache(5)
        split = engine._prefill(ids[0, :-1].tolist(), cache)
        closish(split, whole[:, -2], atol=0.016)
        closish(engine._decode(int(ids[0, -1]), cache), whole[:, -1], atol=0.016)
    mtp = load_qwen4_model(tmp_path, ple_path=source, load_mtp=True)
    assert mtp.mtp is not None and mtp.lm_head.size == cfg.vocab_size
    assert loads[-1].endswith("text-2.safetensors")
    reads.clear()
    closish(mtp.compute_full_logits_1d(x), reference.lm_head(x))
    closish(
        mtp.lm_head_slice(x, [100, 1, 100]),
        reference.lm_head(x)[mx.array([100, 1, 100])],
    )
    assert not reads
    h = rand((1, 2, 128))
    emb = rand((1, 2, 32))
    closish(mtp.mtp.fuse_inputs(emb, h), reference.mtp.fuse_inputs(emb, h))
    assert (
        isinstance(mtp.layers[0].mlp.shared_expert_gate, nn.QuantizedLinear)
        == quantized
    )
    mtp.close()


@pytest.mark.parametrize(
    ("bits", "group_size"), [(3, 32), (4, 32), (6, 32), (8, 32), (8, 64)]
)
def test_ple_affine_widths_and_sidecar(tmp_path, bits, group_size):
    p = tmp_path / "table.safetensors"
    src = rand((12, 64))
    packed = mx.quantize(src, group_size=group_size, bits=bits)
    prefix = "layers.1.ple.ple_embedding.ngram_embedding.shards.0."
    mx.save_safetensors(
        str(p), dict(zip((prefix + k for k in ("weight", "scales", "biases")), packed))
    )
    ref = mx.dequantize(
        packed[0],
        packed[1].astype(mx.float32),
        packed[2].astype(mx.float32),
        group_size=group_size,
        bits=bits,
    ).astype(mx.bfloat16)
    sidecar = tmp_path / "table.rows"
    with DiskBackedShardedEmbedding(p, row_width=64) as reader:
        rows = reader.lookup_rows_cpu([7, 2, 11, 7])
        closish(mx.array(rows).view(mx.bfloat16), ref[mx.array([7, 2, 11, 7])])
        if bits == 4:
            build_ple_sidecar(reader, sidecar)
    if bits == 4:
        with DiskBackedShardedEmbedding(p, sidecar=sidecar) as reader:
            np.testing.assert_array_equal(reader.lookup_rows_cpu([7, 2, 11, 7]), rows)


def test_fp8_block_conversion():
    raw = mx.array([[56, 64, 48], [64, 56, 48], [48, 64, 56]], dtype=mx.uint8)
    scales = mx.array([[1, 3], [4, 2]], dtype=mx.bfloat16)
    expected = mx.array([[1, 2, 1.5], [2, 1, 1.5], [2, 8, 2]], dtype=mx.bfloat16)
    closish(restore_fp8(raw, scales, (2, 2)), expected)
    closish(restore_fp8(raw[1:], scales, (2, 2), [1, 2]), expected[1:])


def test_single_file_fp8_experts_and_cold_head(tmp_path, cfg):
    model = Qwen4LanguageModel(cfg)
    model.apply(lambda w: w.astype(mx.bfloat16))
    weights = dict(tree_flatten(model.parameters()))
    gate_up = []
    for i in range(cfg.num_experts):
        pair = []
        for name in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"model.layers.0.mlp.experts.{i}.{name}"
            weight = rand((32, 32))
            scale = mx.full((2, 2), 0.5, dtype=mx.bfloat16)
            weights[prefix + ".weight"] = raw = mx.to_fp8(weight)
            weights[prefix + ".weight_scale_inv"] = scale
            if name != "down_proj":
                pair.append(mx.from_fp8(raw, dtype=mx.bfloat16) * 0.5)
        gate_up.append(mx.concatenate(pair, axis=0))
    for name in list(weights):
        if name.startswith("layers.0.mlp.switch_mlp."):
            del weights[name]
    raw = mx.to_fp8(rand((cfg.vocab_size, 32)))
    weights["lm_head.weight"] = raw
    weights["lm_head.weight_scale_inv"] = mx.full(
        (cfg.vocab_size // 16, 2), 0.25, dtype=mx.bfloat16
    )
    config = asdict(cfg)
    config["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [16, 16],
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    loaded = load_qwen4_model(tmp_path, sample_indices=[1, 80, 10])
    try:
        closish(loaded.layers[0].mlp.switch_mlp.gate_up_proj.weight, mx.stack(gate_up))
        x = rand((32,))
        expected = x @ (mx.from_fp8(raw, dtype=mx.bfloat16) * 0.25).T
        closish(loaded.compute_full_logits_1d(x), expected)
        closish(loaded.lm_head_slice(x, [31, 99, 1]), expected[mx.array([31, 99, 1])])
    finally:
        loaded.close()


@pytest.mark.parametrize("bits", [None, 4])
def test_lm_head_tiles_nan_and_telemetry(cfg, bits):
    matrix = rand((181, cfg.hidden_size))
    x = rand((cfg.hidden_size,))
    head = (
        HeadRows(matrix)
        if bits is None
        else HeadRows(
            *mx.quantize(matrix, group_size=32, bits=bits),
            spec={"group_size": 32, "bits": bits, "mode": "affine"},
        )
    )
    allowed = mx.arange(head.size) % 3 == 0
    dense = head(x).astype(mx.float32)
    top = mx.sort(dense)[-2:]
    lse = mx.logsumexp(dense)
    entropy = -mx.sum(mx.exp(dense - lse) * (dense - lse))
    expected_stats = mx.stack(
        (
            lse,
            entropy,
            top[1] - top[0],
            mx.logsumexp(mx.where(allowed, dense, -mx.inf)),
        )
    )
    for tile_rows in (None, 13):
        idx_only, none_stats = _argmax_bf16_single_pass(x, head, tile_rows=tile_rows)
        assert idx_only.item() == mx.argmax(dense).item() and none_stats is None
        idx, stats = _argmax_bf16_single_pass(
            x, head, tile_rows=tile_rows, telemetry=True, valid_mask=allowed
        )
        assert idx.item() == mx.argmax(dense).item()
        closish(stats, expected_stats, atol=3e-6)
        nan_idx, nan_stats = _argmax_bf16_single_pass(
            x * mx.nan, head, tile_rows=tile_rows, telemetry=True, valid_mask=allowed
        )
        assert nan_idx.item() == -1 and mx.all(mx.isnan(nan_stats)).item()
        assert (
            _argmax_bf16_single_pass(x * mx.nan, head, tile_rows=tile_rows)[0].item()
            == -1
        )
    tied = HeadRows(mx.zeros_like(matrix))
    assert _argmax_bf16_single_pass(x, tied, tile_rows=13)[0].item() == 0
    assert _argmax_bf16_single_pass(x, tied)[0].item() == 0


class _ScriptedModel(Qwen4LanguageModel):
    """Use the real output reducer and sampler with deterministic next logits."""

    def __init__(self, cfg, vocab, script):
        super().__init__(
            replace(
                cfg,
                vocab_size=vocab,
                hidden_size=vocab,
                num_hidden_layers=0,
                layer_types=[],
            )
        )
        self.active_vocab_size = vocab
        self.lm_head = HeadRows(mx.eye(vocab, dtype=mx.bfloat16))
        self.script = iter(script)

    def forward_hidden(self, inputs, cache, **kwargs):
        idx = next(self.script)
        logits = mx.full((self.active_vocab_size,), -30, dtype=mx.bfloat16)
        logits[idx] = 30
        return logits[None, None]


def test_generation_chat_json_and_top128(cfg, toy_dir, monkeypatch):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    a = tok.encode("a")[0]
    model = _ScriptedModel(cfg, tok.mapped_vocab_size, [a, tok.eos_token_id])
    gathered = []
    original = engine_module.gather_topk_stats_mlx

    def capture(logits, **kwargs):
        out = original(logits, **kwargs)
        gathered.append(out[0].shape)
        return out

    monkeypatch.setattr(engine_module, "gather_topk_stats_mlx", capture)
    with FastQwen4Engine(model=model, tokenizer=tok) as engine:
        result = engine.generate(
            "prompt", temperature=0.8, top_p=0.9, collect_telemetry=True
        )
        assert result.text == "a" and result.finish_reason == "stop"
        assert len(result.telemetry[0]) == 4 and gathered == [(1, 128), (1, 128)]
        model.script = iter([a, tok.eos_token_id])
        chat = engine.chat([{"role": "user", "content": "hello"}])
        assert chat.text == "a" and chat.message["content"] == "a"
        model.script = iter(
            tok.encode("b</think>a", allow_special=True) + [tok.eos_token_id]
        )
        chat = engine.chat([{"role": "user", "content": "hello"}], enable_thinking=True)
        assert chat.text == "a" and chat.message["reasoning_content"] == "b"
        schema = {
            "type": "object",
            "properties": {"x": {"enum": [1, 2]}, "y": {"enum": [3, 4]}},
            "required": ["x", "y"],
            "additionalProperties": False,
        }
        helper = Qwen4GrammarHelper(tok, schema)
        assert helper.separators == (", ", ": ") and helper.max_whitespace_run == 32
        assert isinstance(helper.new_matcher(), WhitespaceGuardedMatcher)
        target = tok.encode('{"x": 1, "y": 3}')
        assert target[: len(helper.upfront_ff)] == helper.upfront_ff
        model.script = iter(target[len(helper.upfront_ff) :] + [tok.eos_token_id])
        assert engine.extract_json("prompt", schema) == {"x": 1, "y": 3}
    with pytest.raises(RuntimeError, match="closed"):
        engine.generate("a")


def test_loop_abort_calibration(toy_dir):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    cycle = [11, 12, 13, 14]

    class Accepting:
        def is_accepting(self):
            return True

    assert not _is_repeat_abort(cycle * 4, None, tok)
    assert _is_repeat_abort(cycle * 5, None, tok)
    assert not _is_repeat_abort(cycle * 5, Accepting(), tok)
    assert _is_repeat_abort(cycle * 6, Accepting(), tok)
    assert not _is_repeat_abort(cycle * 6 + list(range(16, 116)) + cycle, None, tok)
    open_ids = tok.encode('{"x": [') + cycle * 6
    assert not _is_repeat_abort(open_ids, Accepting(), tok)
    assert not _is_repeat_abort(open_ids, None, tok)

    # `fs-noar`: non-consecutive structural LaTeX/Markdown/code repetitions MUST NOT abort or penalize
    from fast_shared.grammar import compute_loop_breaker_penalties

    class _StrTok:
        def __init__(self):
            self.vocab = [
                "\\frac", "{1}{", "2", "} + ", "4", "8", "16", "32", "64",
                " |", "\n", "| ", "if ", "x == ", ":\n    return ",
            ]
            self.to_id = {s: i + 100 for i, s in enumerate(self.vocab)}
            self.to_str = {i + 100: s for i, s in enumerate(self.vocab)}

        def decode(self, ids):
            return "".join(self.to_str.get(int(i), "?") for i in ids)

        def decode_bytes(self, ids):
            return self.decode(ids).encode("utf-8")

    st = _StrTok()
    frac_ids = []
    for d in ("2", "4", "8", "16", "32", "64"):
        frac_ids.extend([st.to_id["\\frac"], st.to_id["{1}{"], st.to_id[d], st.to_id["} + "]])
    assert not _is_repeat_abort(frac_ids, None, st)
    assert compute_loop_breaker_penalties(frac_ids[:-1], decode_fn=st.decode) == {}

    tbl_ids = []
    for d in ("2", "4", "8", "16", "32", "64"):
        tbl_ids.extend([st.to_id["| "], st.to_id[d], st.to_id[" |"], st.to_id["\n"]])
    assert not _is_repeat_abort(tbl_ids, None, st)
    assert compute_loop_breaker_penalties(tbl_ids[:-1], decode_fn=st.decode) == {}

    py_ids = []
    for d in ("2", "4", "8", "16", "32", "64"):
        py_ids.extend([st.to_id["if "], st.to_id["x == "], st.to_id[d], st.to_id[":\n    return "], st.to_id[d], st.to_id["\n"]])
    assert not _is_repeat_abort(py_ids, None, st)
    assert compute_loop_breaker_penalties(py_ids[:-1], decode_fn=st.decode) == {}

    # Genuine stuck long-period loop (p=12 x 16 = 192 tokens) IS still caught
    assert _is_repeat_abort(list(range(200, 212)) * 16, None, st)


def test_restores_wired_and_cache_caps(monkeypatch):
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    host = 24 << 30
    limits = {"cache": 1 << 30, "wired": 0}

    def setter(key):
        def set_limit(n):
            previous, limits[key] = limits[key], n
            return previous

        return set_limit

    monkeypatch.setattr(engine_module, "_metal_active", lambda: True)
    monkeypatch.setattr(engine_module, "host_phys_memory_bytes", lambda **_: host)
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 20 << 30}
    )
    monkeypatch.setattr(mx, "set_wired_limit", setter("wired"))
    monkeypatch.setattr(mx, "set_cache_limit", setter("cache"))
    with pytest.raises(RuntimeError, match="test"):
        with Qwen4MemoryLimits(), Qwen4MemoryLimits():
            assert limits == {"cache": 256 << 20, "wired": 72 * host // 100}
            raise RuntimeError("test")
    assert limits == {"cache": 1 << 30, "wired": 0}
    limits.update(wired=1 << 30, cache=0)
    with Qwen4MemoryLimits():
        assert limits == {"cache": 0, "wired": 1 << 30}
    assert limits == {"cache": 0, "wired": 1 << 30}


def test_qwen4_memory_limits_host_zero_48g_and_worker_env_cap(monkeypatch):
    limits = {"cache": 1 << 30, "wired": 0}

    def setter(key):
        def set_limit(n):
            previous, limits[key] = limits[key], n
            return previous

        return set_limit

    monkeypatch.setattr(engine_module, "_metal_active", lambda: True)
    monkeypatch.setattr(mx, "set_wired_limit", setter("wired"))
    monkeypatch.setattr(mx, "set_cache_limit", setter("cache"))

    # 1. host_bytes=0 fallback must NOT set wired limit to 0; uses rec_max_bytes safely.
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    monkeypatch.setattr(engine_module, "host_phys_memory_bytes", lambda **_: 0)
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 16 << 30}
    )
    with Qwen4MemoryLimits():
        assert limits["wired"] == (16 << 30)
    assert limits["wired"] == 0

    # 2. 48 GiB M4 Pro uses canonical 0.75 * 48 GiB = 36 GiB when env unset.
    monkeypatch.setattr(engine_module, "host_phys_memory_bytes", lambda **_: 48 << 30)
    monkeypatch.setattr(
        mx, "device_info", lambda: {"max_recommended_working_set_size": 40_200_896_512}
    )
    with Qwen4MemoryLimits():
        assert limits["wired"] == (36 << 30)
    assert limits["wired"] == 0

    # 3. Stricter FAST_WORKER_SAFE_WIRED_LIMIT_BYTES cap is honored.
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(10 << 30))
    with Qwen4MemoryLimits():
        assert limits["wired"] == (10 << 30)
    assert limits["wired"] == 0


@pytest.mark.parametrize("quantized", [False, True])
def test_release_packed_projections(cfg, quantized):
    model = Qwen4LanguageModel(cfg)
    model.apply(lambda w: w.astype(mx.bfloat16))
    if quantized:
        nn.quantize(model, group_size=32, bits=4)
    ids = [mx.array([[1]]), mx.array([[2, 3, 4]])]
    expected = [model.forward_hidden(x) for x in ids]
    model.pack()
    assert model.layers[0].linear_attn.in_proj_qkv is not None
    model.pack(release_sources=True)
    assert model.layers[0].linear_attn.in_proj_qkv is None
    assert model.layers[0].attn_hyper_connection.block_inject_weight is None
    assert model.layers[1].self_attn.indexer.index_qk_proj is None
    assert model.layers[0].mlp.shared_expert.up_proj is None
    # Packing an already released model stays valid.
    model.pack(release_sources=True)
    for x, y in zip(ids, expected):
        closish(model.forward_hidden(x), y)


def test_head_padding_preserves_selection_and_argmax(cfg):
    w, s, b = mx.quantize(rand((13, cfg.hidden_size)), group_size=32, bits=4)
    head = HeadRows(
        w, s, b, spec=dict(mode="affine", bits=4, group_size=32), bias=rand((13,))
    )
    padded = head.pad_for_qmv()
    assert padded.weight.shape[0] == 16
    assert padded.size == head.size == padded.select(slice(None, 16)).size == 13
    assert padded.pad_for_qmv() is padded
    x = rand((cfg.hidden_size,))
    for rows in (slice(None), slice(None, None, -1), [12, 0, 4]):
        closish(padded.select(rows)(x), head.select(rows)(x))
    closish(padded(x), head(x))
    closish(padded.exact_row(x), head.exact_row(x))
    model = Qwen4LanguageModel(cfg)
    model.lm_head = padded
    assert model.lm_head_argmax(x)[1].item() == mx.argmax(head(x)).item()


def test_chat_reasoning_effort_and_history(cfg, toy_dir, monkeypatch):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    body = tok.encode("b</think>a", allow_special=True) + [tok.eos_token_id]
    model = _ScriptedModel(cfg, tok.mapped_vocab_size, body)
    seen = []
    original = tok.apply_chat_template

    def template(messages, **kwargs):
        ids = original(messages, **kwargs)
        seen.append((kwargs, ids))
        return ids

    monkeypatch.setattr(tok, "apply_chat_template", template)
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a", "reasoning_content": "previous thought"},
        {"role": "user", "content": "next"},
    ]
    with FastQwen4Engine(model=model, tokenizer=tok) as engine:
        answer = engine.chat(messages, reasoning_effort="low", preserve_thinking=False)
    assert answer.message["reasoning_content"] == "b"
    assert answer.message["content"] == "a"
    options, ids = seen[0]
    assert options["reasoning_effort"] == "low" and not options["preserve_thinking"]
    assert "previous thought" not in tok.decode(ids, skip_special_tokens=False)


def test_generate_skips_disabled_penalties(cfg, toy_dir, monkeypatch):  # noqa: F811
    tok = Qwen4Tokenizer(toy_dir)
    a = tok.encode("a")[0]
    model = _ScriptedModel(cfg, tok.mapped_vocab_size, [a, a, a, tok.eos_token_id])
    monkeypatch.setattr(
        engine_module,
        "compute_loop_breaker_penalties",
        lambda *args, **kwargs: pytest.fail("called while loop_abort=False"),
    )
    with FastQwen4Engine(model=model, tokenizer=tok) as engine:
        result = engine.generate("prompt", loop_abort=False)
    assert result.token_ids == [a, a, a] and result.finish_reason == "stop"


def test_ple_row_cache_hit_eviction_and_close(tmp_path, monkeypatch):
    path = tmp_path / "rows.safetensors"
    weight = rand((4, 128))
    mx.save_safetensors(str(path), {"test.shards.0.weight": weight})
    table = DiskBackedShardedEmbedding(path, prefix="test", max_entries=2)
    reads = []
    original = table._read_row

    def read(row):
        reads.append(row)
        return original(row)

    monkeypatch.setattr(table, "_read_row", read)
    table.lookup_rows_cpu([0, 1, 0])
    table.lookup_rows_cpu([0])
    table.lookup_rows_cpu([2])
    assert list(table._row_cache) == [0, 2]
    rows = table.lookup_rows_cpu([1, 0])
    assert reads == [0, 1, 2, 1]
    np.testing.assert_array_equal(
        rows, np.array(weight[mx.array([1, 0])].view(mx.uint16))
    )
    table.close()
    assert not table._row_cache
    with pytest.raises(RuntimeError, match="closed"):
        table.lookup_rows_cpu([0])


def test_switch_glu_contiguous_lhs_matches_indexed(cfg):
    switch = Qwen4SparseMoeBlock(cfg).switch_mlp
    for layer in (switch.gate_up_proj, switch.down_proj):
        w, s, b = mx.quantize(rand(layer.weight.shape), group_size=32, bits=4)
        layer.weight, layer.scales, layer.biases = w, s, b
        layer.spec = dict(mode="affine", group_size=32, bits=4)
    x = rand((36, cfg.hidden_size))
    ids = mx.random.randint(0, cfg.num_experts, (36, cfg.num_experts_per_tok))
    order = mx.argsort(ids.reshape(-1))
    rhs = ids.reshape(-1)[order]
    lhs = order // ids.shape[-1]
    pre = switch.gate_up_proj(x[:, None], lhs, rhs)
    gate, up = mx.split(pre, 2, axis=-1)
    values = switch.down_proj(
        fused_swiglu(gate, up), mx.arange(order.size, dtype=mx.uint32), rhs
    )
    expected = values[mx.argsort(order)].reshape(*ids.shape, cfg.hidden_size)
    closish(switch(x, ids), expected)


def test_qwen4_engine_indexer_mode_32b_plumbing_cpu(cfg, toy_dir):
    """Verify `fs-jmrp`: `Qwen4LanguageModel.make_cache` and `FastQwen4Engine` plumb `indexer_mode` & `mrope` guard."""
    cfg_128 = replace(cfg, indexer_head_dim=128)
    model = Qwen4LanguageModel(cfg_128)
    tok = Qwen4Tokenizer(toy_dir)

    # Default make_cache keeps bf16 indexer with zero 32B sketch state
    c_def = model.make_cache(64)
    assert c_def.layers[1].indexer_mode == "bf16"
    assert c_def.layers[1]._indexer_32b is None

    # Opt-in rb2_112_32b & composed_jensen_32b construct QSAIndexer32BCache
    c_rb = model.make_cache(64, indexer_mode="rb2_112_32b")
    assert c_rb.layers[1].indexer_mode == "rb2_112_32b"
    assert c_rb.layers[1]._indexer_32b is not None

    c_cmp = model.make_cache(64, indexer_mode="composed_jensen_32b", indexer_jensen_beta=0.35)
    assert c_cmp.layers[1].indexer_mode == "composed_jensen_32b"
    assert c_cmp.layers[1]._indexer_32b is not None
    assert c_cmp.layers[1]._indexer_32b.jensen_beta == pytest.approx(0.35)

    # Validation on FastQwen4Engine.__init__
    with pytest.raises(ValueError, match="indexer_mode"):
        FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False, indexer_mode="bad_mode")
    with pytest.raises(ValueError, match="indexer_jensen_beta"):
        FastQwen4Engine(
            model=model,
            tokenizer=tok,
            load_mtp=False,
            indexer_mode="composed_jensen_32b",
            indexer_jensen_beta=-0.1,
        )

    # Engine _make_b1_cache preserves rb2_112_32b across MRoPE, downgrades composed_jensen_32b on MRoPE
    eng_cmp = FastQwen4Engine(
        model=model,
        tokenizer=tok,
        load_mtp=False,
        indexer_mode="composed_jensen_32b",
        indexer_jensen_beta=0.25,
    )
    try:
        c_txt = eng_cmp._make_b1_cache(64, mrope=False)
        assert c_txt.layers[1].indexer_mode == "composed_jensen_32b"
        assert c_txt.layers[1]._indexer_32b is not None
        c_vlm = eng_cmp._make_b1_cache(64, mrope=True)
        assert c_vlm.layers[1].indexer_mode == "bf16"
        assert c_vlm.layers[1]._indexer_32b is None
    finally:
        eng_cmp.close()

    eng_rb = FastQwen4Engine(
        model=model,
        tokenizer=tok,
        load_mtp=False,
        indexer_mode="rb2_112_32b",
    )
    try:
        c_vlm_rb = eng_rb._make_b1_cache(64, mrope=True)
        assert c_vlm_rb.layers[1].indexer_mode == "rb2_112_32b"
        assert c_vlm_rb.layers[1]._indexer_32b is not None
    finally:
        eng_rb.close()
