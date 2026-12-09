"""100% CPU-only unit tests for zero-spike direct L5 checkpoint loading and FastQwen4Engine wiring.

Strictly forces `mx.set_default_device(mx.cpu)` across every test so Metal GPU is NEVER touched.
"""

from __future__ import annotations

from collections.abc import Iterator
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
    FastE8SwitchGLUAdapter,
    install_e8_adapters_from_dir,
    quantize_e8_layer_weights,
)
from fast_shared.l5_io import (
    install_l5_adapters_from_dir,
    save_l5_layer_safetensors,
    write_l5_manifest,
)
from fast_shared.l5_metal import (
    DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS,
    FastL5SwitchGLUAdapter,
    quantize_l5_layer_weights,
)


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    """Ensure every test in this module executes strictly on CPU."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _tiny_qwen4_cfg(*, num_experts: int = 8, top_k: int = 4) -> Qwen4Config:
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


def _save_multi_shard_and_l5(
    base_dir: Path,
    l5_dir: Path,
    cfg: Qwen4Config,
    *,
    l5_layers: tuple[int, ...] = (0, 1),
    e8_dir: Path | None = None,
    e8_layers: tuple[int, ...] = (),
    projection_specs: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Build a 2-shard checkpoint (1 shared shard + 1 MoE-only shard) and matching L5 (and optional E8) dir."""
    base_dir.mkdir(parents=True, exist_ok=True)
    l5_dir.mkdir(parents=True, exist_ok=True)
    if e8_dir is not None:
        e8_dir.mkdir(parents=True, exist_ok=True)

    mx.random.seed(53)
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
    l5_layer_files: dict[int, str] = {}
    e8_layer_files: dict[str, str] = {}
    proj_specs = projection_specs or {}

    for li in range(cfg.num_hidden_layers):
        gu_key = f"layers.{li}.mlp.switch_mlp.gate_up_proj.weight"
        dn_key = f"layers.{li}.mlp.switch_mlp.down_proj.weight"
        gu = params.pop(gu_key)
        dn = params.pop(dn_key)

        if li in l5_layers:
            prefix = f"layers.{li}.mlp.switch_mlp"
            gu_spec = proj_specs.get(f"{prefix}.gate_up_proj", {})
            dn_spec = proj_specs.get(f"{prefix}.down_proj", {})
            gu_f = quantize_l5_layer_weights(
                gu,
                box_bits=int(gu_spec.get("box_bits", 4)),
                encoder_mode="fast",
                input_transform=str(gu_spec.get("input_transform", "fwht64")),
                rht_block_size=int(gu_spec.get("rht_block_size", 64)),
                rht_seed=int(gu_spec.get("rht_seed", 1000)),
                use_subgain=bool(gu_spec.get("use_subgain", True)),
                symmetric=bool(gu_spec.get("symmetric", True)),
                alpha_grid=(3.50,) if int(gu_spec.get("box_bits", 4)) == 4 else (2.10,),
            )
            dn_f = quantize_l5_layer_weights(
                dn,
                box_bits=int(dn_spec.get("box_bits", 4)),
                encoder_mode="fast",
                input_transform=str(dn_spec.get("input_transform", "fwht64")),
                rht_block_size=int(dn_spec.get("rht_block_size", 64)),
                rht_seed=int(dn_spec.get("rht_seed", 1000)),
                use_subgain=bool(dn_spec.get("use_subgain", True)),
                symmetric=bool(dn_spec.get("symmetric", True)),
                alpha_grid=(3.50,) if int(dn_spec.get("box_bits", 4)) == 4 else (2.10,),
            )
            assert isinstance(gu_f, mx.array) and isinstance(dn_f, mx.array)
            rel_name = save_l5_layer_safetensors(
                l5_dir,
                li,
                {
                    f"{prefix}.gate_up_proj.fused": gu_f,
                    f"{prefix}.down_proj.fused": dn_f,
                },
            )
            l5_layer_files[li] = rel_name

        if e8_dir is not None and li in e8_layers:
            gu_c, gu_s = quantize_e8_layer_weights(
                gu, bits=3, apply_fwht=True, symmetric=True, alpha_grid=(1.75,)
            )
            dn_c, dn_s = quantize_e8_layer_weights(
                dn, bits=3, apply_fwht=True, symmetric=True, alpha_grid=(1.75,)
            )
            rel_e8 = f"e8_layer_{li:02d}.safetensors"
            prefix = f"layers.{li}.mlp.switch_mlp"
            mx.save_safetensors(
                str(e8_dir / rel_e8),
                {
                    f"{prefix}.gate_up_proj.codes": gu_c,
                    f"{prefix}.gate_up_proj.scales": gu_s,
                    f"{prefix}.down_proj.codes": dn_c,
                    f"{prefix}.down_proj.scales": dn_s,
                },
            )
            e8_layer_files[str(li)] = rel_e8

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
    if l5_layer_files:
        write_l5_manifest(
            l5_dir,
            kind="moe",
            layer_files=l5_layer_files,
            box_bits=4,
            symmetric=True,
            use_subgain=True,
            input_transform="fwht64",
            rht_block_size=64,
            projection_specs=proj_specs or None,
        )
    if e8_dir is not None and e8_layer_files:
        (e8_dir / "e8_manifest.json").write_text(
            json.dumps(
                {"bits": 3, "symmetric": True, "layer_files": e8_layer_files},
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
    mx.eval(arr_bf)  # guard: allow-eval
    return np.asarray(arr_bf.view(mx.uint16))


def test_l5_direct_load_skips_moe_shard_and_matches_zero_ulp_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen4_cfg()
    base_dir = tmp_path / "base"
    l5_dir = tmp_path / "l5"
    proj_specs = {
        "layers.1.mlp.switch_mlp.down_proj": {
            "box_bits": 3,
            "input_transform": "rht4096",
            "rht_block_size": 64,
            "rht_seed": 2026,
        }
    }
    shared_shard, moe_shard = _save_multi_shard_and_l5(
        base_dir, l5_dir, cfg, projection_specs=proj_specs
    )

    opened_base_shards: list[str] = []
    opened_l5_shards: list[str] = []
    accessed_base_keys: list[str] = []
    real_load = ckpt_mod.mx.load
    base_resolved = base_dir.resolve()
    l5_resolved = l5_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        raw = real_load(path, *args, **kwargs)
        if p.parent == base_resolved:
            opened_base_shards.append(p.name)
            return _SpyDict(raw, accessed_base_keys)
        if p.parent == l5_resolved:
            opened_l5_shards.append(p.name)
        return raw

    monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
    direct = load_qwen4_model(
        base_dir,
        l5_dir=l5_dir,
        l5_backend="simdgroup",
        cold_expert_offload_ratio=0.0,
    )
    monkeypatch.setattr(ckpt_mod.mx, "load", real_load)

    try:
        # Zero-spike invariants: MoE-only base shard NEVER opened, zero base MoE keys read!
        assert opened_base_shards == [shared_shard]
        assert moe_shard not in opened_base_shards
        assert sorted(opened_l5_shards) == [
            "l5_layer_00.safetensors",
            "l5_layer_01.safetensors",
        ]
        assert not any(
            "mlp.switch_mlp." in k or "mlp.experts." in k for k in accessed_base_keys
        )

        stats = direct._l5_load_stats
        assert stats is not None
        assert stats["loaded_l5_layers"] == [0, 1]
        assert stats["loaded_l5_layer_count"] == 2
        assert stats["skipped_moe_tensor_count"] == 18
        assert stats["total_base_shards"] == 2
        assert stats["opened_base_shards"] == 1
        assert stats["skipped_moe_only_shards"] == [moe_shard]

        for li in range(cfg.num_hidden_layers):
            sw = direct.layers[li].mlp.switch_mlp
            assert isinstance(sw, FastL5SwitchGLUAdapter)
            assert sw.fused_swiglu_min_rows == DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS == 256
            assert sw.backend == "simdgroup"
            assert sw.gate_up_proj.dual_grid is False
            assert sw.down_proj.dual_grid is False
        # Per-projection override respected & manifest dual_grid matches raw quantize_l5_layer_weights default
        from fast_shared.l5_io import discover_l5_layer_files

        man_l5 = discover_l5_layer_files(l5_dir)
        assert man_l5.dual_grid is False
        assert direct.layers[1].mlp.switch_mlp.down_proj.box_bits == 3
        assert direct.layers[1].mlp.switch_mlp.down_proj.input_transform == "rht4096"

        # Guard against garbage==garbage manifest mismatch: verify high cosine vs unquantized base SwitchGLU
        # BEFORE post-hoc install, then verify 0.0 ULP bit-exact parity AFTER post-hoc install!
        ref = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
        try:
            x_sw = mx.random.normal((2, cfg.hidden_size), dtype=mx.bfloat16) * 0.25
            e_idx = mx.array([[0, 1], [2, 3]], dtype=mx.uint32)
            y_dir_sw = direct.layers[0].mlp.switch_mlp(x_sw, e_idx)
            y_base_sw = ref.layers[0].mlp.switch_mlp(x_sw, e_idx)
            mx.eval(y_dir_sw, y_base_sw)
            a_sw = np.asarray(y_dir_sw.astype(mx.float32), dtype=np.float64).ravel()
            b_sw = np.asarray(y_base_sw.astype(mx.float32), dtype=np.float64).ravel()
            assert float(np.dot(a_sw, b_sw) / (np.linalg.norm(a_sw) * np.linalg.norm(b_sw) + 1e-12)) > 0.90

            install_l5_adapters_from_dir(ref, l5_dir, backend="simdgroup")

            toks_b1 = mx.array([[3, 17, 42, 8]], dtype=mx.int32)
            c_dir1 = direct.make_cache(16, batch_size=1)
            c_ref1 = ref.make_cache(16, batch_size=1)
            assert np.array_equal(_bf16_u16(direct(toks_b1, cache=c_dir1)), _bf16_u16(ref(toks_b1, cache=c_ref1)))

            next_b1 = mx.array([[19]], dtype=mx.int32)
            assert np.array_equal(_bf16_u16(direct(next_b1, cache=c_dir1)), _bf16_u16(ref(next_b1, cache=c_ref1)))

            toks_b4 = mx.array(
                [[1, 5, 9], [2, 6, 10], [3, 7, 11], [4, 8, 12]], dtype=mx.int32
            )
            c_dir4 = direct.make_cache(16, batch_size=4)
            c_ref4 = ref.make_cache(16, batch_size=4)
            assert np.array_equal(_bf16_u16(direct(toks_b4, cache=c_dir4)), _bf16_u16(ref(toks_b4, cache=c_ref4)))

            next_b4 = mx.array([[21], [22], [23], [24]], dtype=mx.int32)
            assert np.array_equal(_bf16_u16(direct(next_b4, cache=c_dir4)), _bf16_u16(ref(next_b4, cache=c_ref4)))
        finally:
            ref.close()
    finally:
        direct.close()


def test_engine_l5_wiring_auto_offload_bypass_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen4_cfg()
    base_dir = tmp_path / "base"
    l5_dir = tmp_path / "l5"
    shared_shard, moe_shard = _save_multi_shard_and_l5(base_dir, l5_dir, cfg)

    def fake_resolve(ratio: Any, *, num_experts: int, **kwargs: Any) -> float:
        del num_experts, kwargs
        return 0.375 if ratio == "auto" else 0.0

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
    with FastQwen4Engine(
        base_dir,
        tokenizer=_DummyTokenizer(),
        l5_dir=l5_dir,
        l5_backend="simdgroup",
        l5_fused_swiglu_min_rows=128,
    ) as eng:
        assert opened_base == [shared_shard]
        assert moe_shard not in opened_base
        assert eng._l5_dir == l5_dir.resolve()
        assert eng._l5_backend == "simdgroup"
        assert eng.model._expert_offload_pool is None
        assert eng.model._cold_expert_offload_ratio == 0.0
        assert eng.model.layers[0].mlp.switch_mlp.fused_swiglu_min_rows == 128
        logits = eng.model(mx.array([[5, 11]], dtype=mx.int32))
        mx.eval(logits)  # guard: allow-eval
        assert logits.shape == (1, 2, cfg.vocab_size)
    monkeypatch.setattr(ckpt_mod.mx, "load", real_load)

    # Default l5_dir=None loads standard _SwitchGLU untouched
    default_model = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
    try:
        assert default_model._l5_dir is None
        assert default_model._l5_load_stats is None
        for li in range(cfg.num_hidden_layers):
            assert isinstance(default_model.layers[li].mlp.switch_mlp, _SwitchGLU)
    finally:
        default_model.close()

    with pytest.raises(ValueError, match="l5_backend"):
        FastQwen4Engine(
            base_dir, tokenizer=_DummyTokenizer(), l5_dir=l5_dir, l5_backend="bogus"
        )
    with pytest.raises(ValueError, match="l5_fused_swiglu_min_rows"):
        FastQwen4Engine(
            base_dir, tokenizer=_DummyTokenizer(), l5_dir=l5_dir, l5_fused_swiglu_min_rows=-1
        )


def test_partial_l5_dir_e8_conflict_and_disjoint_e8_l5_mix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen4_cfg()
    base_dir = tmp_path / "base"
    l5_partial = tmp_path / "l5_partial"
    e8_overlap = tmp_path / "e8_overlap"
    e8_disjoint = tmp_path / "e8_disjoint"

    # Build base + L5 on layer 1 + E8 on layer 0 (disjoint)
    shared_shard, moe_shard = _save_multi_shard_and_l5(
        base_dir, l5_partial, cfg, l5_layers=(1,), e8_dir=e8_disjoint, e8_layers=(0,)
    )

    # Partial L5 only: layer 0 stays _SwitchGLU, layer 1 becomes FastL5SwitchGLUAdapter
    hybrid = load_qwen4_model(
        base_dir,
        l5_dir=l5_partial,
        l5_backend="simdgroup",
        cold_expert_offload_ratio=0.0,
    )
    try:
        assert isinstance(hybrid.layers[0].mlp.switch_mlp, _SwitchGLU)
        assert isinstance(hybrid.layers[1].mlp.switch_mlp, FastL5SwitchGLUAdapter)
        assert hybrid._l5_load_stats["loaded_l5_layers"] == [1]
        assert hybrid._l5_load_stats["skipped_moe_tensor_count"] == 9

        ref = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
        try:
            install_l5_adapters_from_dir(ref, l5_partial, backend="simdgroup")
            toks = mx.array([[2, 9, 15]], dtype=mx.int32)
            assert np.array_equal(_bf16_u16(hybrid(toks)), _bf16_u16(ref(toks)))
        finally:
            ref.close()
    finally:
        hybrid.close()

    # Disjoint E8 (layer 0) + L5 (layer 1) covers ALL layers -> skips MoE shard & bypasses offload!
    monkeypatch.setattr(
        ckpt_mod,
        "resolve_cold_expert_offload_ratio",
        lambda ratio, *, num_experts, **kw: 0.375 if ratio == "auto" else 0.0,
    )
    opened: list[str] = []
    real_load = ckpt_mod.mx.load
    base_resolved = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        if p.parent == base_resolved:
            opened.append(p.name)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
    mixed = load_qwen4_model(
        base_dir,
        e8_dir=e8_disjoint,
        e8_backend="simdgroup",
        l5_dir=l5_partial,
        l5_backend="simdgroup",
    )
    monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
    try:
        assert opened == [shared_shard]
        assert moe_shard not in opened
        assert mixed._expert_offload_pool is None
        assert mixed._cold_expert_offload_ratio == 0.0
        assert isinstance(mixed.layers[0].mlp.switch_mlp, FastE8SwitchGLUAdapter)
        assert isinstance(mixed.layers[1].mlp.switch_mlp, FastL5SwitchGLUAdapter)

        ref2 = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
        try:
            install_e8_adapters_from_dir(ref2, e8_disjoint, backend="simdgroup")
            install_l5_adapters_from_dir(ref2, l5_partial, backend="simdgroup")
            toks = mx.array([[4, 12, 20]], dtype=mx.int32)
            assert np.array_equal(_bf16_u16(mixed(toks)), _bf16_u16(ref2(toks)))
        finally:
            ref2.close()
    finally:
        mixed.close()

    # Overlapping E8 + L5 on layer 1 MUST raise ValueError
    e8_overlap.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(e8_overlap / "e8_layer_01.safetensors"),
        {"layers.1.mlp.switch_mlp.gate_up_proj.codes": mx.zeros((1,), dtype=mx.uint32)},
    )
    (e8_overlap / "e8_manifest.json").write_text(
        json.dumps({"bits": 3, "symmetric": True, "layer_files": {"1": "e8_layer_01.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting e8_dir and l5_dir"):
        load_qwen4_model(
            base_dir, e8_dir=e8_overlap, l5_dir=l5_partial, cold_expert_offload_ratio=0.0
        )

    # Dense manifest rejected on Qwen4 MoE loader & out-of-range layer rejected
    dense_l5 = tmp_path / "l5_dense_wrong_kind"
    rel_d = save_l5_layer_safetensors(
        dense_l5, 0, {"layers.0.mlp.down_proj.fused": mx.zeros((4, 6), dtype=mx.uint32)}
    )
    write_l5_manifest(dense_l5, kind="dense", layer_files={0: rel_d})
    with pytest.raises(ValueError, match="requires L5 manifest kind"):
        load_qwen4_model(base_dir, l5_dir=dense_l5, cold_expert_offload_ratio=0.0)

    bad_range = tmp_path / "l5_bad_range"
    rel_b = save_l5_layer_safetensors(
        bad_range, 9, {"layers.9.mlp.switch_mlp.gate_up_proj.fused": mx.zeros((1, 4, 6), dtype=mx.uint32)}
    )
    write_l5_manifest(bad_range, kind="moe", layer_files={9: rel_b})
    with pytest.raises(ValueError, match="out of range"):
        load_qwen4_model(base_dir, l5_dir=bad_range, cold_expert_offload_ratio=0.0)
