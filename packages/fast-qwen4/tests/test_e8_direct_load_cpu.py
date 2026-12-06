"""Unit tests for zero-spike direct E8 checkpoint loading and FastQwen4Engine wiring."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

import fast_qwen4._checkpoint as ckpt_mod
from fast_qwen4 import FastQwen4Engine, Qwen4Config, Qwen4LanguageModel, load_qwen4_model
from fast_qwen4.model import _SwitchGLU
from fast_shared.e8_lattice import (
    DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS,
    FastE8SwitchGLUAdapter,
    install_e8_adapters_from_dir,
    quantize_e8_layer_weights,
)
from fast_shared.hw_check import supports_metal4_bf16


def _tiny_e8_cfg(*, num_experts: int = 8, top_k: int = 4) -> Qwen4Config:
    """Tiny 2-layer Qwen4 config with hidden_size & moe_intermediate_size divisible by 64."""
    return Qwen4Config(
        hidden_size=64,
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
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )


def _save_multi_shard_and_e8(
    base_dir: Path,
    e8_dir: Path,
    cfg: Qwen4Config,
    *,
    e8_layers: tuple[int, ...] = (0, 1),
) -> tuple[str, str]:
    """Build a 2-shard checkpoint (1 shared shard + 1 MoE-only shard) and matching E8 dir."""
    base_dir.mkdir(parents=True, exist_ok=True)
    e8_dir.mkdir(parents=True, exist_ok=True)

    mx.random.seed(41)
    model = Qwen4LanguageModel(cfg)
    model.apply(
        lambda w: mx.random.normal(w.shape, dtype=mx.bfloat16) * 0.08
        if w.dtype == mx.float32
        else w
    )
    params = dict(tree_flatten(model.parameters()))
    params["layers.0.linear_attn.conv1d.weight"] = params[
        "layers.0.linear_attn.conv1d.weight"
    ].swapaxes(1, 2)

    quant = {"group_size": 32, "bits": 4}
    non_moe_shard: dict[str, mx.array] = {}
    moe_only_shard: dict[str, mx.array] = {}
    e8_layer_files: dict[str, str] = {}

    for li in range(cfg.num_hidden_layers):
        gu_key = f"layers.{li}.mlp.switch_mlp.gate_up_proj.weight"
        dn_key = f"layers.{li}.mlp.switch_mlp.down_proj.weight"
        gu = params.pop(gu_key)
        dn = params.pop(dn_key)

        if li in e8_layers:
            gu_c, gu_s = quantize_e8_layer_weights(
                gu, bits=3, apply_fwht=True, symmetric=True, alpha_grid=(1.75,)
            )
            dn_c, dn_s = quantize_e8_layer_weights(
                dn, bits=3, apply_fwht=True, symmetric=True, alpha_grid=(1.75,)
            )
            rel_name = f"e8_layer_{li:02d}.safetensors"
            prefix = f"layers.{li}.mlp.switch_mlp"
            mx.save_safetensors(
                str(e8_dir / rel_name),
                {
                    f"{prefix}.gate_up_proj.codes": gu_c,
                    f"{prefix}.gate_up_proj.scales": gu_s,
                    f"{prefix}.down_proj.codes": dn_c,
                    f"{prefix}.down_proj.scales": dn_s,
                },
            )
            e8_layer_files[str(li)] = rel_name

        gate, up = mx.split(gu, 2, axis=-2)
        for proj_name, tensor in (("gate_proj", gate), ("up_proj", up), ("down_proj", dn)):
            qw, qs, qb = mx.quantize(tensor, group_size=32, bits=4)
            base_k = f"language_model.model.layers.{li}.mlp.switch_mlp.{proj_name}"
            moe_only_shard[f"{base_k}.weight"] = qw
            moe_only_shard[f"{base_k}.scales"] = qs
            moe_only_shard[f"{base_k}.biases"] = qb

    for k, arr in sorted(params.items()):
        non_moe_shard[f"language_model.model.{k}"] = arr

    data = asdict(cfg)
    data["quantization"] = quant
    (base_dir / "config.json").write_text(
        json.dumps({"text_config": data, "quantization": quant}),
        encoding="utf-8",
    )
    (base_dir / "tiktoken.model").write_text("", encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    shared_shard_name = "model-00001-of-00002.safetensors"
    moe_shard_name = "model-00002-of-00002.safetensors"
    mx.save_safetensors(str(base_dir / shared_shard_name), non_moe_shard)
    mx.save_safetensors(str(base_dir / moe_shard_name), moe_only_shard)

    weight_map = {k: shared_shard_name for k in non_moe_shard}
    weight_map.update({k: moe_shard_name for k in moe_only_shard})
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )
    (e8_dir / "e8_manifest.json").write_text(
        json.dumps(
            {
                "bits": 3,
                "symmetric": True,
                "layer_files": e8_layer_files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return shared_shard_name, moe_shard_name


class _SpyDict(dict):
    def __init__(self, inner: dict[str, Any], accessed: list[str]) -> None:
        super().__init__(inner)
        self._accessed = accessed

    def __getitem__(self, key: str) -> Any:
        self._accessed.append(key)
        return super().__getitem__(key)


class _DummyTokenizer:
    mapped_vocab_size = 96
    eos_token_id = 0
    endoftext_id = 0


def _bf16_u16(arr: mx.array) -> np.ndarray:
    arr_bf = arr.astype(mx.bfloat16)
    mx.eval(arr_bf)
    return np.asarray(arr_bf.view(mx.uint16))


@pytest.mark.parametrize(
    "device",
    [mx.gpu, mx.cpu] if mx.metal.is_available() else [mx.cpu],
)
def test_e8_direct_load_skips_moe_shard_and_matches_zero_ulp_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: mx.Device,
) -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(device)
    try:
        cfg = _tiny_e8_cfg()
        base_dir = tmp_path / "base"
        e8_dir = tmp_path / "e8"
        shared_shard, moe_shard = _save_multi_shard_and_e8(base_dir, e8_dir, cfg)

        opened_base_shards: list[str] = []
        opened_e8_shards: list[str] = []
        accessed_base_keys: list[str] = []
        real_load = ckpt_mod.mx.load
        base_resolved = base_dir.resolve()
        e8_resolved = e8_dir.resolve()

        def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
            p = Path(path).resolve()
            raw = real_load(path, *args, **kwargs)
            if p.parent == base_resolved:
                opened_base_shards.append(p.name)
                return _SpyDict(raw, accessed_base_keys)
            if p.parent == e8_resolved:
                opened_e8_shards.append(p.name)
            return raw

        monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
        direct = load_qwen4_model(
            base_dir,
            e8_dir=e8_dir,
            e8_backend="simdgroup",
            cold_expert_offload_ratio=0.0,
        )
        monkeypatch.setattr(ckpt_mod.mx, "load", real_load)

        try:
            # Zero-spike invariants: MoE-only base shard NEVER opened, zero base MoE keys read!
            assert opened_base_shards == [shared_shard]
            assert moe_shard not in opened_base_shards
            assert sorted(opened_e8_shards) == [
                "e8_layer_00.safetensors",
                "e8_layer_01.safetensors",
            ]
            assert not any(
                "mlp.switch_mlp." in k or "mlp.experts." in k for k in accessed_base_keys
            )

            stats = direct._e8_load_stats
            assert stats is not None
            assert stats["loaded_e8_layers"] == [0, 1]
            assert stats["skipped_moe_tensor_count"] == 18
            assert stats["total_base_shards"] == 2
            assert stats["opened_base_shards"] == 1
            assert stats["skipped_moe_only_shards"] == [moe_shard]

            for li in range(cfg.num_hidden_layers):
                sw = direct.layers[li].mlp.switch_mlp
                assert isinstance(sw, FastE8SwitchGLUAdapter)
                assert sw.fused_swiglu_min_rows == DEFAULT_E8_FUSED_SWIGLU_MIN_ROWS == 256
                assert sw.backend == "simdgroup"

            # Compare against standard load + post-hoc E8 swap: MUST be 0.0 ULP bit-exact!
            ref = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
            try:
                install_e8_adapters_from_dir(ref, e8_dir, backend="simdgroup")

                # B=1 prefill + 1-token decode parity (0.0 ULP!)
                toks_b1 = mx.array([[3, 17, 42, 8]], dtype=mx.int32)
                c_dir1 = direct.make_cache(16, batch_size=1)
                c_ref1 = ref.make_cache(16, batch_size=1)
                out_dir_p1 = direct(toks_b1, cache=c_dir1)
                out_ref_p1 = ref(toks_b1, cache=c_ref1)
                assert np.array_equal(_bf16_u16(out_dir_p1), _bf16_u16(out_ref_p1))

                next_b1 = mx.array([[19]], dtype=mx.int32)
                out_dir_d1 = direct(next_b1, cache=c_dir1)
                out_ref_d1 = ref(next_b1, cache=c_ref1)
                assert np.array_equal(_bf16_u16(out_dir_d1), _bf16_u16(out_ref_d1))

                # B=4 prefill + decode parity (0.0 ULP!)
                toks_b4 = mx.array(
                    [[1, 5, 9], [2, 6, 10], [3, 7, 11], [4, 8, 12]], dtype=mx.int32
                )
                c_dir4 = direct.make_cache(16, batch_size=4)
                c_ref4 = ref.make_cache(16, batch_size=4)
                out_dir_p4 = direct(toks_b4, cache=c_dir4)
                out_ref_p4 = ref(toks_b4, cache=c_ref4)
                assert np.array_equal(_bf16_u16(out_dir_p4), _bf16_u16(out_ref_p4))

                next_b4 = mx.array([[21], [22], [23], [24]], dtype=mx.int32)
                out_dir_d4 = direct(next_b4, cache=c_dir4)
                out_ref_d4 = ref(next_b4, cache=c_ref4)
                assert np.array_equal(_bf16_u16(out_dir_d4), _bf16_u16(out_ref_d4))
            finally:
                ref.close()
        finally:
            direct.close()
    finally:
        mx.set_default_device(prev_dev)


def test_engine_e8_wiring_auto_offload_bypass_and_default_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if mx.metal.is_available() else mx.cpu)
    try:
        cfg = _tiny_e8_cfg()
        base_dir = tmp_path / "base"
        e8_dir = tmp_path / "e8"
        shared_shard, moe_shard = _save_multi_shard_and_e8(base_dir, e8_dir, cfg)

        # Simulate a 24 GB Mac where resolve_cold_expert_offload_ratio("auto") would activate offload.
        def fake_resolve(ratio: Any, *, num_experts: int, **kwargs: Any) -> float:
            del num_experts, kwargs
            if ratio == "auto":
                return 0.375
            return 0.0

        monkeypatch.setattr(ckpt_mod, "resolve_cold_expert_offload_ratio", fake_resolve)

        opened_base: list[str] = []
        real_load = ckpt_mod.mx.load
        base_resolved = base_dir.resolve()

        def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
            p = Path(path).resolve()
            if p.parent == base_resolved:
                opened_base.append(p.name)
            return real_load(path, *args, **kwargs)

        monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
        backend = "nax" if (mx.metal.is_available() and supports_metal4_bf16()) else "auto"
        with FastQwen4Engine(
            base_dir,
            tokenizer=_DummyTokenizer(),
            e8_dir=e8_dir,
            e8_backend=backend,
        ) as eng:
            assert opened_base == [shared_shard]
            assert moe_shard not in opened_base
            assert eng._e8_dir == e8_dir.resolve()
            assert eng._e8_backend == backend
            assert eng.model._expert_offload_pool is None
            assert eng.model._cold_expert_offload_ratio == 0.0
            logits = eng.model(mx.array([[5, 11]], dtype=mx.int32))
            mx.eval(logits)
            assert logits.shape == (1, 2, cfg.vocab_size)
        monkeypatch.setattr(ckpt_mod.mx, "load", real_load)

        # Default e8_dir=None loads standard _SwitchGLU untouched from both shards.
        opened_default: list[str] = []

        def spy_default(path: str, *args: Any, **kwargs: Any) -> Any:
            opened_default.append(Path(path).name)
            return real_load(path, *args, **kwargs)

        monkeypatch.setattr(ckpt_mod.mx, "load", spy_default)
        default_model = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
        monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
        try:
            assert sorted(opened_default) == sorted([shared_shard, moe_shard])
            assert default_model._e8_dir is None
            assert default_model._e8_load_stats is None
            for li in range(cfg.num_hidden_layers):
                assert isinstance(default_model.layers[li].mlp.switch_mlp, _SwitchGLU)
        finally:
            default_model.close()

        with pytest.raises(ValueError, match="e8_backend"):
            FastQwen4Engine(
                base_dir, tokenizer=_DummyTokenizer(), e8_dir=e8_dir, e8_backend="bogus"
            )
    finally:
        mx.set_default_device(prev_dev)


def test_partial_e8_dir_hybrid_load_and_validation(tmp_path: Path) -> None:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if mx.metal.is_available() else mx.cpu)
    try:
        cfg = _tiny_e8_cfg()
        base_dir = tmp_path / "base"
        partial_e8_dir = tmp_path / "e8_partial"
        _save_multi_shard_and_e8(base_dir, partial_e8_dir, cfg, e8_layers=(0,))

        hybrid = load_qwen4_model(
            base_dir,
            e8_dir=partial_e8_dir,
            e8_backend="simdgroup",
            cold_expert_offload_ratio=0.0,
        )
        try:
            assert isinstance(hybrid.layers[0].mlp.switch_mlp, FastE8SwitchGLUAdapter)
            assert isinstance(hybrid.layers[1].mlp.switch_mlp, _SwitchGLU)
            assert hybrid._e8_load_stats["loaded_e8_layers"] == [0]
            assert hybrid._e8_load_stats["skipped_moe_tensor_count"] == 9

            ref = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
            try:
                install_e8_adapters_from_dir(ref, partial_e8_dir, backend="simdgroup")
                toks = mx.array([[2, 9, 15]], dtype=mx.int32)
                assert np.array_equal(_bf16_u16(hybrid(toks)), _bf16_u16(ref(toks)))
            finally:
                ref.close()
        finally:
            hybrid.close()

        # Out-of-range layer index in e8_manifest.json must raise ValueError.
        bad_dir = tmp_path / "e8_bad"
        bad_dir.mkdir()
        mx.save_safetensors(
            str(bad_dir / "e8_layer_09.safetensors"),
            {"layers.9.mlp.switch_mlp.gate_up_proj.codes": mx.zeros((1,), dtype=mx.uint32)},
        )
        (bad_dir / "e8_manifest.json").write_text(
            json.dumps({"bits": 3, "symmetric": True, "layer_files": {"9": "e8_layer_09.safetensors"}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="out of range"):
            load_qwen4_model(base_dir, e8_dir=bad_dir, cold_expert_offload_ratio=0.0)
    finally:
        mx.set_default_device(prev_dev)
