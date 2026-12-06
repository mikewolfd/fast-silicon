"""CPU 0.0 ULP parity, eviction, overflow, and coherency tests for unified-memory LRU MoE slab."""

from dataclasses import asdict
import json

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import (
    Qwen4Config,
    Qwen4LanguageModel,
    load_qwen4_model,
    resolve_cold_expert_offload_ratio,
)
from fast_qwen4.cli import _validate_common_args, build_parser
from fast_qwen4.expert_offload import (
    DEFAULT_24GB_OFFLOAD_RATIO,
    select_hot_expert_ids,
    slab_capacity_for_ratio,
)


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(17)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _tiny_cfg(*, num_experts: int = 16, top_k: int = 4) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=32,
        vocab_size=96,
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
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )


def _save_synthetic_checkpoint(
    directory,
    cfg: Qwen4Config,
    *,
    layout: str = "split_stacked",
    quantized: bool = True,
):
    mx.random.seed(23)
    model = Qwen4LanguageModel(cfg)
    model.apply(
        lambda w: mx.random.normal(w.shape, dtype=mx.bfloat16) * 0.08
        if w.dtype == mx.float32
        else w
    )
    quant = {}
    params = dict(tree_flatten(model.parameters()))
    params["layers.0.linear_attn.conv1d.weight"] = params[
        "layers.0.linear_attn.conv1d.weight"
    ].swapaxes(1, 2)

    if quantized:
        quant = {"group_size": 32, "bits": 4}
        for li in range(cfg.num_hidden_layers):
            gu_key = f"layers.{li}.mlp.switch_mlp.gate_up_proj.weight"
            dn_key = f"layers.{li}.mlp.switch_mlp.down_proj.weight"
            gu = params.pop(gu_key)
            dn = params.pop(dn_key)
            if layout == "split_stacked":
                gate, up = mx.split(gu, 2, axis=-2)
                for proj_name, tensor in (("gate_proj", gate), ("up_proj", up), ("down_proj", dn)):
                    qw, qs, qb = mx.quantize(tensor, group_size=32, bits=4)
                    base = f"layers.{li}.mlp.switch_mlp.{proj_name}"
                    params[f"{base}.weight"] = qw
                    params[f"{base}.scales"] = qs
                    params[f"{base}.biases"] = qb
            elif layout == "fused_stacked":
                for proj_name, tensor in (("gate_up_proj", gu), ("down_proj", dn)):
                    qw, qs, qb = mx.quantize(tensor, group_size=32, bits=4)
                    base = f"layers.{li}.mlp.switch_mlp.{proj_name}"
                    params[f"{base}.weight"] = qw
                    params[f"{base}.scales"] = qs
                    params[f"{base}.biases"] = qb
            else:
                raise ValueError(f"Unsupported quantized layout: {layout}")
    else:
        for li in range(cfg.num_hidden_layers):
            gu_key = f"layers.{li}.mlp.switch_mlp.gate_up_proj.weight"
            dn_key = f"layers.{li}.mlp.switch_mlp.down_proj.weight"
            gu = params.pop(gu_key)
            dn = params.pop(dn_key)
            if layout == "split_stacked":
                gate, up = mx.split(gu, 2, axis=-2)
                params[f"layers.{li}.mlp.switch_mlp.gate_proj.weight"] = gate
                params[f"layers.{li}.mlp.switch_mlp.up_proj.weight"] = up
                params[f"layers.{li}.mlp.switch_mlp.down_proj.weight"] = dn
            elif layout == "fused_stacked":
                params[f"layers.{li}.mlp.experts.gate_up_proj"] = gu
                params[f"layers.{li}.mlp.experts.down_proj"] = dn
            elif layout == "per_expert":
                gate, up = mx.split(gu, 2, axis=-2)
                for eid in range(cfg.num_experts):
                    params[f"layers.{li}.mlp.experts.{eid}.gate_proj.weight"] = gate[eid]
                    params[f"layers.{li}.mlp.experts.{eid}.up_proj.weight"] = up[eid]
                    params[f"layers.{li}.mlp.experts.{eid}.down_proj.weight"] = dn[eid]
            else:
                raise ValueError(f"Unsupported layout: {layout}")

    data = asdict(cfg)
    data["quantization"] = quant
    (directory / "config.json").write_text(
        json.dumps({"text_config": data, "quantization": quant})
    )

    shards = ({}, {})
    index = {}
    for i, (key, arr) in enumerate(sorted(params.items())):
        full_key = f"language_model.model.{key}"
        shards[i % 2][full_key] = arr
    for idx, tensors in enumerate(shards):
        fname = f"model-0000{idx + 1}-of-00002.safetensors"
        mx.save_safetensors(str(directory / fname), tensors)
        for k in tensors:
            index[k] = fname
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )


def test_ratio_policy_and_slab_capacity():
    assert resolve_cold_expert_offload_ratio("auto", host_ram_gib=48.0, num_experts=256) == 0.0
    assert resolve_cold_expert_offload_ratio("auto", host_ram_gib=36.0, num_experts=256) == 0.0
    assert (
        resolve_cold_expert_offload_ratio("auto", host_ram_gib=24.0, num_experts=256)
        == DEFAULT_24GB_OFFLOAD_RATIO
    )
    assert resolve_cold_expert_offload_ratio("auto", host_ram_gib=24.0, num_experts=8) == 0.0
    assert resolve_cold_expert_offload_ratio("off", host_ram_gib=24.0, num_experts=256) == 0.0
    assert resolve_cold_expert_offload_ratio(False, host_ram_gib=24.0, num_experts=256) == 0.0
    assert resolve_cold_expert_offload_ratio(None, host_ram_gib=24.0, num_experts=256) == 0.0
    assert resolve_cold_expert_offload_ratio("0.50") == pytest.approx(0.50)
    assert resolve_cold_expert_offload_ratio(0.75) == pytest.approx(0.75)

    for bad in (True, -0.1, 0.80, "0.9", "bogus", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            resolve_cold_expert_offload_ratio(bad)

    assert slab_capacity_for_ratio(256, 0.20) == 205
    assert slab_capacity_for_ratio(256, 0.375) == 160
    assert slab_capacity_for_ratio(256, 0.50) == 128

    custom = select_hot_expert_ids(16, 0.25, hot_expert_ids=[14, 2, 7, 0])
    assert custom.tolist() == [0, 2, 7, 14]


@pytest.mark.parametrize(
    "layout,quantized,use_mmap",
    [
        ("split_stacked", True, True),
        ("split_stacked", True, False),
        ("fused_stacked", True, True),
        ("split_stacked", False, True),
        ("fused_stacked", False, True),
        ("per_expert", False, True),
    ],
)
def test_zero_ulp_parity_eviction_overflow_and_coherency(tmp_path, layout, quantized, use_mmap):
    cfg = _tiny_cfg(num_experts=16, top_k=4)
    _save_synthetic_checkpoint(tmp_path, cfg, layout=layout, quantized=quantized)

    resident = load_qwen4_model(tmp_path, cold_expert_offload_ratio=0.0)
    # Ratio 0.50 -> slab capacity S = 8 out of 16 experts (forces evictions + overflow!)
    offloaded = load_qwen4_model(
        tmp_path,
        cold_expert_offload_ratio=0.50,
        cold_expert_use_mmap=use_mmap,
    )
    try:
        assert resident._expert_offload_pool is None
        assert offloaded._expert_offload_pool is not None
        assert offloaded._cold_expert_offload_ratio == pytest.approx(0.50)

        for li in range(cfg.num_hidden_layers):
            assert resident.layers[li].mlp.switch_mlp.gate_up_proj.weight.shape[0] == 16
            assert offloaded.layers[li].mlp.switch_mlp.gate_up_proj.weight.shape[0] == 8
            assert offloaded.layers[li].mlp.switch_mlp.down_proj.weight.shape[0] == 8

        flat_params = dict(tree_flatten(offloaded.parameters()))
        assert all(isinstance(v, mx.array) for v in flat_params.values())

        # 1) B=1 prompt + decode from empty slab (cold demand-fill + evictions)
        tokens_b1 = mx.array([[1, 7, 13, 21, 42]], dtype=mx.int32)
        c_res = resident.make_cache(capacity=32, batch_size=1)
        c_off = offloaded.make_cache(capacity=32, batch_size=1)
        h_res = resident.forward_hidden(tokens_b1, c_res)
        h_off = offloaded.forward_hidden(tokens_b1, c_off)
        np.testing.assert_array_equal(
            np.asarray(h_res.astype(mx.float32)),
            np.asarray(h_off.astype(mx.float32)),
        )

        next_tok = mx.array([[5]], dtype=mx.int32)
        s_res = resident.forward_hidden(next_tok, c_res)
        s_off = offloaded.forward_hidden(next_tok, c_off)
        np.testing.assert_array_equal(
            np.asarray(s_res.astype(mx.float32)),
            np.asarray(s_off.astype(mx.float32)),
        )

        # 2) Large prefill batch (B=4, T=6 -> experts.size=96 >= 64, triggers overflow > S=8!)
        tokens_large = mx.array(
            np.arange(24, dtype=np.int32).reshape(4, 6) % cfg.vocab_size
        )
        hl_res = resident.forward_hidden(tokens_large, resident.make_cache(32, 4))
        hl_off = offloaded.forward_hidden(tokens_large, offloaded.make_cache(32, 4))
        np.testing.assert_array_equal(
            np.asarray(hl_res.astype(mx.float32)),
            np.asarray(hl_off.astype(mx.float32)),
        )

        # 3) Explicit hit, eviction, overflow, and lazy back-to-back coherency tests
        x_test = mx.random.normal((4, cfg.hidden_size), dtype=mx.bfloat16)
        sw_res = resident.layers[0].mlp.switch_mlp
        sw_off = offloaded.layers[0].mlp.switch_mlp

        # All-hit repeat check (same 4 experts twice -> 2nd call must be all_hit!)
        e_set1 = mx.array([[0, 1, 2, 3]], dtype=mx.int32)
        _ = sw_off(x_test[:1], e_set1, exact=False)
        hits_before = offloaded._expert_offload_pool.all_hit_calls
        y_hit_res = sw_res(x_test[:1], e_set1, exact=False)
        y_hit_off = sw_off(x_test[:1], e_set1, exact=False)
        assert offloaded._expert_offload_pool.all_hit_calls > hits_before
        np.testing.assert_array_equal(
            np.asarray(y_hit_res.astype(mx.float32)),
            np.asarray(y_hit_off.astype(mx.float32)),
        )

        # Coherency barrier check: queue y1 WITHOUT evaluating it, then force evictions
        # across all 16 experts before reading y1 and y2!
        e_a = mx.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=mx.int32)
        e_b = mx.array([[8, 9, 10, 11], [12, 13, 14, 15]], dtype=mx.int32)
        y1_off = sw_off(x_test[:2], e_a, exact=False)
        y2_off = sw_off(x_test[2:4], e_b, exact=False)
        y1_res = sw_res(x_test[:2], e_a, exact=False)
        y2_res = sw_res(x_test[2:4], e_b, exact=False)
        np.testing.assert_array_equal(
            np.asarray(y1_res.astype(mx.float32)),
            np.asarray(y1_off.astype(mx.float32)),
        )
        np.testing.assert_array_equal(
            np.asarray(y2_res.astype(mx.float32)),
            np.asarray(y2_off.astype(mx.float32)),
        )

        # Overflow check on BOTH forward_sorted and exact=True (all 16 experts > S=8!)
        e_all16 = mx.array(
            [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
            dtype=mx.int32,
        )
        d_res, inv_res = sw_res.forward_sorted(x_test, e_all16)
        d_off, inv_off = sw_off.forward_sorted(x_test, e_all16)
        np.testing.assert_array_equal(
            np.asarray(d_res[inv_res].astype(mx.float32)),
            np.asarray(d_off[inv_off].astype(mx.float32)),
        )
        ex_res = sw_res(x_test, e_all16, exact=True)
        ex_off = sw_off(x_test, e_all16, exact=True)
        np.testing.assert_array_equal(
            np.asarray(ex_res.astype(mx.float32)),
            np.asarray(ex_off.astype(mx.float32)),
        )

        stats = offloaded._expert_offload_pool.stats()
        assert stats["mode"] == "unified_memory_lru_slab"
        assert stats["slab_slots_per_layer"] == 8
        assert stats["all_hit_calls"] > 0
        assert stats["miss_calls"] > 0
        assert stats["evictions"] > 0
        assert stats["overflow_calls"] > 0
    finally:
        resident.close()
        offloaded.close()
        assert offloaded._expert_offload_pool is None


def test_prewarm_hot_ids_and_fp32_router_parity(tmp_path):
    cfg = _tiny_cfg(num_experts=16, top_k=4)
    _save_synthetic_checkpoint(tmp_path, cfg, layout="split_stacked", quantized=True)

    custom_hot = {
        0: [1, 3, 5, 7, 9, 11, 13, 15],
        1: [0, 2, 4, 6, 8, 10, 12, 14],
    }
    resident = load_qwen4_model(
        tmp_path, fp32_router=True, cold_expert_offload_ratio=0.0
    )
    offloaded = load_qwen4_model(
        tmp_path,
        fp32_router=True,
        cold_expert_offload_ratio=0.0,
        cold_expert_hot_ids=custom_hot,
    )
    try:
        assert offloaded._expert_offload_pool.layers[0]._next_free_slot == 8
        tokens = mx.array([[2, 9, 14, 19, 31, 40]], dtype=mx.int32)
        h_res = resident.forward_hidden(tokens, resident.make_cache(32, 1))
        h_off = offloaded.forward_hidden(tokens, offloaded.make_cache(32, 1))
        np.testing.assert_array_equal(
            np.asarray(h_res.astype(mx.float32)),
            np.asarray(h_off.astype(mx.float32)),
        )
    finally:
        resident.close()
        offloaded.close()


def test_offload_slab_shrinks_active_memory(tmp_path):
    cfg = _tiny_cfg(num_experts=32, top_k=4)
    _save_synthetic_checkpoint(tmp_path, cfg, layout="split_stacked", quantized=True)

    mx.clear_cache()
    resident = load_qwen4_model(tmp_path, cold_expert_offload_ratio=0.0)
    res_active = mx.get_active_memory()
    resident.close()
    del resident
    mx.clear_cache()

    offloaded = load_qwen4_model(tmp_path, cold_expert_offload_ratio=0.50)
    off_active = mx.get_active_memory()
    offloaded.close()
    del offloaded
    mx.clear_cache()

    assert off_active < res_active


def test_cli_cold_expert_offload_validation():
    parser = build_parser()
    for val in ("auto", "off", "0.0", "0.20", "0.50", "0.75"):
        args = parser.parse_args(["generate", "hi", "--cold-expert-offload", val])
        _validate_common_args(args)
    for bad in ("0.8", "-0.1", "invalid"):
        args = parser.parse_args(["generate", "hi", "--cold-expert-offload", bad])
        with pytest.raises(ValueError):
            _validate_common_args(args)
