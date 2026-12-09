"""Pure-CPU tests for Gemma-4 packager precision guards & `train_lora.py` decontamination guard (`fs-8n7v`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import warnings

import numpy as np
import pytest

from fast_gemma4.packager import (
    array_to_raw_tensor,
    is_embed_tokens_key,
    is_lm_head_key,
    is_moe_router_key,
    is_sensitive_vocab_weight_key,
    main as packager_main,
    pack_checkpoint_dir,
    pack_checkpoint_tensors,
    quantize_affine_bits_u32,
    reload_and_dequantize_dir_cpu,
    write_safetensors_dir,
)


def _load_train_lora_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_lora.py"
    spec = importlib.util.spec_from_file_location("train_lora_guard_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_moe_and_vocab_tensors(seed: int = 101) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    return {
        "language_model.model.embed_tokens.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.04, (64, 128)).astype(np.float32), "BF16"
        ),
        "language_model.model.embed_tokens_per_layer.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.04, (64, 128)).astype(np.float32), "BF16"
        ),
        "language_model.lm_head.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.04, (64, 128)).astype(np.float32), "BF16"
        ),
        "language_model.model.layers.0.self_attn.q_proj.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.03, (128, 128)).astype(np.float32), "BF16"
        ),
        "language_model.model.layers.0.mlp.gate_proj.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.03, (128, 128)).astype(np.float32), "BF16"
        ),
        "language_model.model.layers.0.router.proj.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.05, (128, 128)).astype(np.float32), "BF16"
        ),
        "language_model.model.norm.weight": array_to_raw_tensor(
            np.ones((128,), dtype=np.float32), "BF16"
        ),
    }


def test_key_classifiers_distinguish_sensitive_vocab_ple_and_router_cpu() -> None:
    assert is_embed_tokens_key("language_model.model.embed_tokens.weight")
    assert is_embed_tokens_key("model.embed_tokens.weight")
    assert is_embed_tokens_key("embed_tokens.weight")
    assert not is_embed_tokens_key("language_model.model.embed_tokens_per_layer.weight")
    assert not is_embed_tokens_key("custom_embed_tokens.weight")

    assert is_lm_head_key("language_model.lm_head.weight")
    assert is_lm_head_key("lm_head.weight")
    assert not is_lm_head_key("custom_lm_head.weight")

    assert is_sensitive_vocab_weight_key("language_model.model.embed_tokens.weight")
    assert is_sensitive_vocab_weight_key("language_model.lm_head.weight")
    assert is_sensitive_vocab_weight_key("lm_head.weight")
    assert not is_sensitive_vocab_weight_key("language_model.model.embed_tokens_per_layer.weight")
    assert not is_sensitive_vocab_weight_key("custom_embed_tokens.weight")

    assert is_moe_router_key("language_model.model.layers.0.router.proj.weight")
    assert is_moe_router_key("model.layers.3.mlp.router.weight")
    assert is_moe_router_key("router.proj.weight")
    assert not is_moe_router_key("custom_router.proj.weight")
    assert not is_moe_router_key("language_model.model.layers.0.mlp.gate_proj.weight")


def test_moe_router_kept_bf16_in_8bit_and_qat_q4_0_and_config_cpu(tmp_path: Path) -> None:
    """`8bit_bf16_mlp` and `qat_q4_0` keep `router.proj` in BF16 (never quantized) unless overridden."""
    raw = _make_moe_and_vocab_tensors(seed=11)
    src = tmp_path / "src_moe"
    src.mkdir()
    write_safetensors_dir(src, raw)
    (src / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")

    # 1. Default 8bit_bf16_mlp: router.proj MUST remain BF16 with qcfg[router] == False
    dst_8 = tmp_path / "dst_8bit"
    rep_8 = pack_checkpoint_dir(src, dst_8, quant_mode="8bit_bf16_mlp", vocab_out=None)
    _, raw_8, cfg_8 = reload_and_dequantize_dir_cpu(dst_8)
    r_pref = "language_model.model.layers.0.router.proj"
    assert raw_8[f"{r_pref}.weight"].dtype == "BF16"
    assert f"{r_pref}.scales" not in raw_8
    assert f"{r_pref}.biases" not in raw_8
    assert r_pref not in rep_8.quantized_modules
    assert cfg_8["quantization"][r_pref] is False
    assert cfg_8["quantization"]["language_model.model.embed_tokens"]["bits"] == 8
    assert cfg_8["quantization"]["language_model.lm_head"]["bits"] == 8

    # 2. Default qat_q4_0: router.proj stays BF16, embed_tokens & lm_head stay >= 8-bit,
    #    while normal attention/MLP/PLE still quantize to 4-bit!
    dst_q4 = tmp_path / "dst_qat_q4"
    rep_q4 = pack_checkpoint_dir(src, dst_q4, quant_mode="qat_q4_0", vocab_out=None)
    _, raw_q4, cfg_q4 = reload_and_dequantize_dir_cpu(dst_q4)
    assert raw_q4[f"{r_pref}.weight"].dtype == "BF16"
    assert f"{r_pref}.scales" not in raw_q4
    assert cfg_q4["quantization"][r_pref] is False
    assert cfg_q4["quantization"]["language_model.model.embed_tokens"] == {"group_size": 32, "bits": 8}
    assert cfg_q4["quantization"]["language_model.lm_head"] == {"group_size": 32, "bits": 8}
    assert cfg_q4["quantization"]["language_model.model.layers.0.self_attn.q_proj"] == {"group_size": 32, "bits": 4}
    assert cfg_q4["quantization"]["language_model.model.layers.0.mlp.gate_proj"] == {"group_size": 32, "bits": 4}
    assert cfg_q4["quantization"]["language_model.model.embed_tokens_per_layer"] == {"group_size": 32, "bits": 4}
    assert r_pref not in rep_q4.quantized_modules

    # 3. Escape hatch allow_unsafe_low_bit_sensitive=True allows quantizing router & <8-bit vocab
    dst_unsafe = tmp_path / "dst_unsafe_q4"
    pack_checkpoint_dir(
        src,
        dst_unsafe,
        quant_mode="qat_q4_0",
        vocab_out=None,
        allow_unsafe_low_bit_sensitive=True,
    )
    _, raw_u, cfg_u = reload_and_dequantize_dir_cpu(dst_unsafe)
    assert raw_u[f"{r_pref}.weight"].dtype == "U32"
    assert cfg_u["quantization"][r_pref] == {"group_size": 32, "bits": 4}
    assert cfg_u["quantization"]["language_model.model.embed_tokens"] == {"group_size": 32, "bits": 4}
    assert cfg_u["quantization"]["language_model.lm_head"] == {"group_size": 32, "bits": 4}
    prov_u = json.loads((dst_unsafe / "provenance.json").read_text(encoding="utf-8"))
    assert prov_u["quantization_policy"]["allow_unsafe_low_bit_sensitive"] is True


def test_module_bits_override_and_prequantized_precision_guards_cpu(tmp_path: Path) -> None:
    """`module_bits_override` enforces `>= 8-bit` on embed/lm_head & `>= BF16` on router unless escape hatch set."""
    raw = _make_moe_and_vocab_tensors(seed=22)

    # Default (allow_unsafe_low_bit_sensitive=False): warns & clamps embed_tokens/lm_head to 8-bit and keeps router BF16
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        packed, rep = pack_checkpoint_tensors(
            raw,
            strip_multimodal=False,
            keep_mlp_bf16=False,
            group_size=64,
            module_bits_override={
                "embed_tokens": 4,
                "lm_head": 3,
                "layers.0.router.proj": 4,
                "layers.0.mlp.gate_proj": 3,
            },
        )
    msgs = [str(w.message) for w in caught]
    assert any("router" in m and "3 dB/bit" in m for m in msgs)
    assert any("embed_tokens" in m and "8-bit floor" in m for m in msgs)
    assert any("lm_head" in m and "8-bit floor" in m for m in msgs)

    assert packed["language_model.model.layers.0.router.proj.weight"].dtype == "BF16"
    assert "language_model.model.layers.0.router.proj.scales" not in packed
    assert rep.module_quant_meta["language_model.model.embed_tokens"]["bits"] == 8
    assert rep.module_quant_meta["language_model.lm_head"]["bits"] == 8
    assert rep.module_quant_meta["language_model.model.layers.0.mlp.gate_proj"]["bits"] == 3

    # Escape hatch allow_unsafe_low_bit_sensitive=True honors <8-bit overrides with zero warnings
    with warnings.catch_warnings(record=True) as caught_u:
        warnings.simplefilter("always")
        packed_u, rep_u = pack_checkpoint_tensors(
            raw,
            strip_multimodal=False,
            keep_mlp_bf16=False,
            group_size=64,
            module_bits_override={
                "embed_tokens": 4,
                "lm_head": 3,
                "layers.0.router.proj": 4,
                "layers.0.mlp.gate_proj": 3,
            },
            allow_unsafe_low_bit_sensitive=True,
        )
    assert len(caught_u) == 0
    assert packed_u["language_model.model.layers.0.router.proj.weight"].dtype == "U32"
    assert rep_u.module_quant_meta["language_model.model.layers.0.router.proj"]["bits"] == 4
    assert rep_u.module_quant_meta["language_model.model.embed_tokens"]["bits"] == 4
    assert rep_u.module_quant_meta["language_model.lm_head"]["bits"] == 3

    # prequantized_modules fails closed on quantized router or <8-bit vocab unless escape hatch is True
    src = tmp_path / "src_pq_guard"
    src.mkdir()
    write_safetensors_dir(src, raw)
    (src / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")

    qw, qs, qb = quantize_affine_bits_u32(
        raw["language_model.model.layers.0.router.proj.weight"].to_float32(), bits=4, group_size=64
    )
    with pytest.raises(ValueError, match="Refusing prequantized MoE router"):
        pack_checkpoint_dir(
            src,
            tmp_path / "dst_pq_router_fail",
            vocab_out=None,
            prequantized_modules={"language_model.model.layers.0.router.proj": (qw, qs, qb, 4)},
        )

    ew, es, eb = quantize_affine_bits_u32(
        raw["language_model.model.embed_tokens.weight"].to_float32(), bits=4, group_size=64
    )
    with pytest.raises(ValueError, match="Refusing <8-bit prequantized vocab weight"):
        pack_checkpoint_dir(
            src,
            tmp_path / "dst_pq_embed_fail",
            vocab_out=None,
            prequantized_modules={"language_model.model.embed_tokens": (ew, es, eb, 4)},
        )

    # CLI --allow-unsafe-low-bit-sensitive flag works cleanly
    dst_cli = tmp_path / "dst_cli_unsafe"
    rc = packager_main(
        [str(src), str(dst_cli), "--no-vocab-remap", "--quant-mode", "qat_q4_0", "--allow-unsafe-low-bit-sensitive"]
    )
    assert rc == 0
    _, _, cfg_cli = reload_and_dequantize_dir_cpu(dst_cli)
    assert cfg_cli["quantization"]["language_model.model.layers.0.router.proj"]["bits"] == 4


def test_ple_tier_profile_balanced_coexists_with_precision_guards_cpu(tmp_path: Path) -> None:
    """`ple_tier_profile='balanced'` packs tiered PLE (`Q6/Q4/Q3`) while keeping `router.proj` BF16 & `embed_tokens` >= 8-bit."""
    rng = np.random.default_rng(3500)
    v_sz, h_dim, ple_dim, n_layers, n_shared = 8, 128, 64, 35, 20
    raw = {
        "language_model.model.embed_tokens.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.04, (v_sz, h_dim)).astype(np.float32), "BF16"
        ),
        "language_model.model.embed_tokens_per_layer.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.04, (v_sz, n_layers * ple_dim)).astype(np.float32), "BF16"
        ),
        "language_model.lm_head.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.04, (v_sz, h_dim)).astype(np.float32), "BF16"
        ),
        "language_model.model.layers.0.router.proj.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.05, (64, h_dim)).astype(np.float32), "BF16"
        ),
        "language_model.model.norm.weight": array_to_raw_tensor(
            np.ones((h_dim,), dtype=np.float32), "BF16"
        ),
    }
    src = tmp_path / "src_ple_tier"
    dst = tmp_path / "dst_ple_tier"
    src.mkdir()
    write_safetensors_dir(src, raw)
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "text_config": {
                    "num_hidden_layers": n_layers,
                    "num_kv_shared_layers": n_shared,
                    "hidden_size_per_layer_input": ple_dim,
                    "hidden_size": h_dim,
                },
            }
        ),
        encoding="utf-8",
    )

    rep = pack_checkpoint_dir(
        src,
        dst,
        quant_mode="qat_q4_0",
        ple_tier_profile="balanced",
        vocab_out=None,
    )
    assert rep.ple_tiered_meta is not None and rep.ple_tiered_meta["profile"] == "balanced"
    _, raw_out, cfg_out = reload_and_dequantize_dir_cpu(dst)
    qcfg = cfg_out["quantization"]
    assert raw_out["language_model.model.layers.0.router.proj.weight"].dtype == "BF16"
    assert qcfg["language_model.model.layers.0.router.proj"] is False
    assert qcfg["language_model.model.embed_tokens"]["bits"] == 8
    assert qcfg["language_model.lm_head"]["bits"] == 8
    assert qcfg["language_model.model.embed_tokens_per_layer_head"]["bits"] == 6
    assert qcfg["language_model.model.embed_tokens_per_layer_mid"]["bits"] == 4
    assert qcfg["language_model.model.embed_tokens_per_layer_tail"]["bits"] == 3


def test_train_lora_decontamination_guard_and_cli_flags_cpu(tmp_path: Path) -> None:
    """Verify `train_lora.py` CLI decontamination flags and `run_decontamination_guard` (zero GPU/MLX)."""
    train_lora = _load_train_lora_module()
    ap = train_lora.build_arg_parser()

    ns_default = ap.parse_args(["--adapter-dir", str(tmp_path / "a"), "--out-model-dir", str(tmp_path / "o")])
    assert ns_default.decontaminate_benchmarks is True
    assert ns_default.strict_decontaminate is False
    assert ns_default.benchmark_cache_dir is None

    ns_off = ap.parse_args(
        [
            "--adapter-dir",
            str(tmp_path / "a"),
            "--out-model-dir",
            str(tmp_path / "o"),
            "--no-decontaminate-benchmarks",
        ]
    )
    assert ns_off.decontaminate_benchmarks is False

    ns_strict = ap.parse_args(
        [
            "--adapter-dir",
            str(tmp_path / "a"),
            "--out-model-dir",
            str(tmp_path / "o"),
            "--decontaminate-benchmarks",
            "--strict-decontaminate",
            "--benchmark-cache-dir",
            str(tmp_path / "bm"),
        ]
    )
    assert ns_strict.decontaminate_benchmarks is True
    assert ns_strict.strict_decontaminate is True
    assert ns_strict.benchmark_cache_dir == tmp_path / "bm"

    # Build tiny local benchmark cache with 1 leaked math item
    bm_dir = tmp_path / "bm_cache"
    (bm_dir / "math_500").mkdir(parents=True)
    leaked_q = "Find the exact remainder when seven raised to the power ninety nine is divided by eleven."
    (bm_dir / "math_500" / "test.jsonl").write_text(
        json.dumps({"unique_id": "m_test_0", "problem": leaked_q}) + "\n",
        encoding="utf-8",
    )

    vocab = [
        f"<|turn>user\n{leaked_q}<turn|>\n<|turn>model\n",
        "The remainder is 2.<turn|>",
        "<|turn>user\nCount the apples across three freshly picked orchard crates.<turn|>\n<|turn>model\n",
        "There are 42 apples.<turn|>",
    ]
    decode_fn = lambda ids: "".join(vocab[i] for i in ids)
    train_pairs = [([0, 1], 1), ([2, 3], 1)]

    # 1. Default enabled non-strict: drops leaked item, preserves clean item
    clean_pairs, stats = train_lora.run_decontamination_guard(
        train_pairs,
        enabled=True,
        strict=False,
        benchmark_cache_dir=bm_dir,
        decode_fn=decode_fn,
    )
    assert clean_pairs == [([2, 3], 1)]
    assert stats["dropped_records"] == 1
    assert stats["clean_records"] == 1
    assert stats["flagged_by_benchmark"] == {"math_500": 1}

    # 2. Strict mode: fails fast when leak found
    with pytest.raises(ValueError, match="Benchmark contamination detected"):
        train_lora.run_decontamination_guard(
            train_pairs,
            enabled=True,
            strict=True,
            benchmark_cache_dir=bm_dir,
            decode_fn=decode_fn,
        )

    # 3. Disabled mode: passes all pairs unchanged
    all_pairs, stats_off = train_lora.run_decontamination_guard(
        train_pairs,
        enabled=False,
        strict=True,
        benchmark_cache_dir=bm_dir,
        decode_fn=decode_fn,
    )
    assert all_pairs == train_pairs
    assert stats_off["skipped_reason"] == "disabled"

    # 4. Missing cache dir: degrades gracefully when strict=False, fails closed when strict=True (P1 #2)
    all_pairs_miss, stats_miss = train_lora.run_decontamination_guard(
        train_pairs,
        enabled=True,
        strict=False,
        benchmark_cache_dir=tmp_path / "nonexistent_cache",
        decode_fn=decode_fn,
    )
    assert all_pairs_miss == train_pairs
    assert stats_miss["skipped_reason"] == "no_cached_benchmarks"

    with pytest.raises(FileNotFoundError, match="--strict-decontaminate requires cached outcome benchmarks"):
        train_lora.run_decontamination_guard(
            train_pairs,
            enabled=True,
            strict=True,
            benchmark_cache_dir=tmp_path / "nonexistent_cache",
            decode_fn=decode_fn,
        )

    empty_cache_dir = tmp_path / "empty_cache_dir"
    empty_cache_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="--strict-decontaminate requires cached outcome benchmarks"):
        train_lora.run_decontamination_guard(
            train_pairs,
            enabled=True,
            strict=True,
            benchmark_cache_dir=empty_cache_dir,
            decode_fn=decode_fn,
        )


def test_gemma4_router_hoisted_fp32_no_weight_copy_and_singleton_invariance_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-n9uj`: `Gemma4Router` drops redundant `proj_w_f32_t` (-41.25 MiB on 26B-A4B) and is 0.0 ULP batch/singleton-invariant."""
    import mlx.core as mx
    import mlx.nn as nn
    from fast_gemma4.model import Gemma4Router

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(19)
        h_dim, n_exp, top_k = 64, 16, 4
        proj = nn.Linear(h_dim, n_exp, bias=True)
        proj.weight = mx.array(rng.normal(0.0, 0.1, size=(n_exp, h_dim)).astype(np.float32), dtype=mx.bfloat16)
        proj.bias = mx.array(rng.normal(0.0, 0.05, size=(n_exp,)).astype(np.float32), dtype=mx.bfloat16)
        scale = mx.ones((h_dim,), dtype=mx.bfloat16)
        per_exp = mx.array(rng.uniform(0.5, 1.5, size=(n_exp,)).astype(np.float32), dtype=mx.bfloat16)

        router = Gemma4Router(
            proj,
            scale,
            per_exp,
            hidden_size=h_dim,
            top_k=top_k,
            eps=1e-6,
            dtype=mx.bfloat16,
        )
        # No redundant FP32 weight copy retained
        assert getattr(router, "proj_w_f32_t", None) is None

        x_3d = mx.array(rng.normal(0.0, 0.5, size=(1, 8, h_dim)).astype(np.float32), dtype=mx.bfloat16)
        b1_idx, b1_w = [], []
        for i in range(8):
            idx_i, w_i = router(x_3d[:, i : i + 1, :], singleton=True)
            mx.eval(idx_i, w_i)
            b1_idx.append(np.asarray(idx_i[0, 0]))
            b1_w.append(np.asarray(w_i[0, 0]))
        ref_idx = np.stack(b1_idx, axis=0)
        ref_w = np.stack(b1_w, axis=0)

        for singleton in (False, True):
            idx_b, w_b = router(x_3d, singleton=singleton)
            mx.eval(idx_b, w_b)
            assert np.array_equal(np.asarray(idx_b[0]), ref_idx)
            assert np.array_equal(np.asarray(w_b[0]).view(np.uint32), ref_w.view(np.uint32))

        # QuantizedLinear fallback stays singleton=True safe
        monkeypatch.setenv("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", "1")
        wq, sc, bi = mx.quantize(proj.weight, group_size=64, bits=8, mode="affine")
        q_proj = nn.QuantizedLinear(h_dim, n_exp, bias=False, group_size=64, bits=8, mode="affine")
        q_proj.weight, q_proj.scales, q_proj.biases = wq, sc, bi
        q_router = Gemma4Router(
            q_proj,
            scale,
            per_exp,
            hidden_size=h_dim,
            top_k=top_k,
            eps=1e-6,
            dtype=mx.bfloat16,
        )
        q_b1_idx, q_b1_w = [], []
        for i in range(8):
            qi, qw = q_router(x_3d[:, i : i + 1, :], singleton=True)
            mx.eval(qi, qw)
            q_b1_idx.append(np.asarray(qi[0, 0]))
            q_b1_w.append(np.asarray(qw[0, 0]))
        q_idx_s, q_w_s = q_router(x_3d, singleton=True)
        mx.eval(q_idx_s, q_w_s)
        assert np.array_equal(np.asarray(q_idx_s[0]), np.stack(q_b1_idx, axis=0))
        assert np.array_equal(np.asarray(q_w_s[0]).view(np.uint32), np.stack(q_b1_w, axis=0).view(np.uint32))
    finally:
        mx.set_default_device(prev_dev)
