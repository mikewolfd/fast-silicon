"""Pure-CPU E2E regression tests for BUG-6: PROUD runtime bypass, OAS/OOD train_lora wiring, Qwen3/Qwen4 hooks, and Playbook gate."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.subspace_adapter import (
    DEFAULT_RESIDUAL_CLAMP_RATIO,
    CleanAnchorCovarianceCollector,
    OodEarlyAbortGuard,
    ProudAdapterRuntime,
    ProudClampedBypassModule,
    StationaryProudClampedAdapter,
    compute_proud_basis_fp64,
    load_proud_adapter_npz,
    save_proud_adapter_npz,
)


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _load_train_lora_module() -> Any:
    script_path = Path(__file__).resolve().parents[3] / "packages" / "fast-gemma4" / "scripts" / "train_lora.py"
    spec = importlib.util.spec_from_file_location("_test_train_lora_e2e_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_q4_linear(in_f: int, out_f: int, *, seed: int = 7) -> nn.QuantizedLinear:
    mx.random.seed(seed)
    lin = nn.Linear(in_f, out_f, bias=False)
    lin.weight = (mx.random.normal((out_f, in_f)) * (1.0 / math.sqrt(in_f))).astype(mx.bfloat16)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
    mx.eval(qlin.weight, qlin.scales, qlin.biases)
    return qlin


def test_proud_runtime_q4_zero_ulp_immutability_and_exact_clamped_parity_cpu(tmp_path: Path) -> None:
    """Round-trip save/load proud_basis.npz -> ProudAdapterRuntime.batch_scope on 4-bit QuantizedLinear.

    Proves:
      1. 0-ULP immutability of QuantizedLinear (weight, scales, biases) BEFORE, DURING, and AFTER batch_scope.
      2. Exact clamped residual parity vs StationaryProudClampedAdapter (including active 0.15x norm clamp under 50x B).
      3. Works on nn.QuantizedLinear, nn.Linear, dict modules, and callable MLP modules with no `.weight`.
    """
    rng = np.random.default_rng(20261209)
    d, r = 64, 8
    u_true, _ = np.linalg.qr(rng.standard_normal((d, 10)))
    c_clean = (u_true * np.linspace(30.0, 2.0, 10)) @ u_true.T + 0.05 * np.eye(d)
    g_prev = rng.standard_normal((d, d))
    proud = compute_proud_basis_fp64(c_clean, g_prev, rank=r, shrinkage_mode="oas", n_samples=24)
    p_mat = proud["P"]
    # Intentionally large B (50x) so the 0.15x residual norm clamp MUST actively engage!
    b_mat = (rng.standard_normal((d, r)) * 50.0).astype(np.float32)

    class _SimpleMLP(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.proj = _make_q4_linear(dim, dim, seed=19)

        def __call__(self, x: mx.array) -> mx.array:
            return self.proj(x)

    class _MockModel:
        def __init__(self) -> None:
            self.layers: list[Any] = [
                {"o_proj": _make_q4_linear(d, d, seed=11)},
                {"o_proj": nn.Linear(d, d, bias=False)},
                SimpleNamespace(mlp=_SimpleMLP(d)),
            ]
            self.layers[1]["o_proj"].weight = mx.array(
                (rng.standard_normal((d, d)) * (1.0 / math.sqrt(d))).astype(np.float32),
                dtype=mx.bfloat16,
            )
            mx.eval(self.layers[1]["o_proj"].weight)

    model = _MockModel()
    q_orig = model.layers[0]["o_proj"]
    lin_orig = model.layers[1]["o_proj"]
    mlp_orig = model.layers[2].mlp

    qw_before = np.array(q_orig.weight, copy=True)
    qs_before = np.array(q_orig.scales.view(mx.uint16), copy=True)
    qb_before = np.array(q_orig.biases.view(mx.uint16), copy=True)
    lw_before = np.array(lin_orig.weight.view(mx.uint16), copy=True)

    npz_path = save_proud_adapter_npz(
        tmp_path / "proud_basis.npz",
        p_fixed={"l0_o_proj": p_mat, "l1_o_proj": p_mat, "layers.2.mlp": p_mat},
        b_weights={"l0_o_proj": b_mat, "l1_o_proj": b_mat, "layers.2.mlp": b_mat},
        adapter_id="q4_e2e_v1",
        norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO,
    )
    payload = load_proud_adapter_npz(npz_path)
    assert payload.adapter_id == "q4_e2e_v1"
    assert payload.norm_clamp_ratio == pytest.approx(DEFAULT_RESIDUAL_CLAMP_RATIO)
    assert set(payload.p_fixed.keys()) == {"l0_o_proj", "l1_o_proj", "layers.2.mlp"}

    # Reference StationaryProudClampedAdapter
    ref_adapter = StationaryProudClampedAdapter(p_mat, d, norm_clamp_ratio=DEFAULT_RESIDUAL_CLAMP_RATIO)
    ref_adapter.B = mx.array(b_mat, dtype=mx.float32)

    x_in = mx.array(rng.standard_normal((2, 5, d)).astype(np.float32), dtype=mx.bfloat16)
    y_q_base = q_orig(x_in)
    y_l_base = lin_orig(x_in)
    y_m_base = mlp_orig(x_in)
    ref_q_delta, _ = ref_adapter(x_in, y_q_base)
    ref_l_delta, _ = ref_adapter(x_in, y_l_base)
    ref_m_delta, _ = ref_adapter(x_in, y_m_base)
    y_q_ref = y_q_base + ref_q_delta.astype(y_q_base.dtype)
    y_l_ref = y_l_base + ref_l_delta.astype(y_l_base.dtype)
    y_m_ref = y_m_base + ref_m_delta.astype(y_m_base.dtype)
    mx.eval(y_q_base, y_l_base, y_m_base, y_q_ref, y_l_ref, y_m_ref)

    rt = ProudAdapterRuntime(model, payload)
    with rt.batch_scope(enabled=True) as n_wrapped:
        assert n_wrapped == 3
        assert rt.is_merged is True
        assert isinstance(model.layers[0]["o_proj"], ProudClampedBypassModule)
        assert isinstance(model.layers[1]["o_proj"], ProudClampedBypassModule)
        assert isinstance(model.layers[2].mlp, ProudClampedBypassModule)

        # Base weights MUST stay 0-ULP immutable DURING batch_scope!
        assert np.array_equal(np.array(q_orig.weight), qw_before)
        assert np.array_equal(np.array(q_orig.scales.view(mx.uint16)), qs_before)
        assert np.array_equal(np.array(q_orig.biases.view(mx.uint16)), qb_before)
        assert np.array_equal(np.array(model.layers[0]["o_proj"].weight), qw_before)
        assert np.array_equal(np.array(lin_orig.weight.view(mx.uint16)), lw_before)

        y_q_rt = model.layers[0]["o_proj"](x_in)
        y_l_rt = model.layers[1]["o_proj"](x_in)
        y_m_rt = model.layers[2].mlp(x_in)
        mx.eval(y_q_rt, y_l_rt, y_m_rt)

        # Exact bit-for-bit parity vs StationaryProudClampedAdapter across Q4, Linear, and MLP
        np.testing.assert_array_equal(np.asarray(y_q_rt.astype(mx.float32)), np.asarray(y_q_ref.astype(mx.float32)))
        np.testing.assert_array_equal(np.asarray(y_l_rt.astype(mx.float32)), np.asarray(y_l_ref.astype(mx.float32)))
        np.testing.assert_array_equal(np.asarray(y_m_rt.astype(mx.float32)), np.asarray(y_m_ref.astype(mx.float32)))

        # Hard 0.15x RMS norm clamp strictly enforced despite 50x B blowup!
        for y_rt, y_b in ((y_q_rt, y_q_base), (y_l_rt, y_l_base), (y_m_rt, y_m_base)):
            diff = (y_rt - y_b).astype(mx.float32)
            yb32 = y_b.astype(mx.float32)
            ratio = mx.sqrt(mx.mean(diff * diff, axis=-1)) / mx.sqrt(mx.mean(yb32 * yb32, axis=-1) + 1e-6)
            mx.eval(ratio)
            max_r = float(mx.max(ratio).item())
            assert 0.05 < max_r <= 0.155

    # Clean unwrap on exit + 0-ULP base restoration
    assert rt.is_merged is False
    assert model.layers[0]["o_proj"] is q_orig
    assert model.layers[1]["o_proj"] is lin_orig
    assert model.layers[2].mlp is mlp_orig
    assert np.array_equal(np.array(q_orig.weight), qw_before)
    assert np.array_equal(np.array(q_orig.scales.view(mx.uint16)), qs_before)
    assert np.array_equal(np.array(q_orig.biases.view(mx.uint16)), qb_before)
    assert np.array_equal(np.array(lin_orig.weight.view(mx.uint16)), lw_before)


def test_train_lora_proud_export_oas_default_and_ood_guard_wiring_cpu(tmp_path: Path) -> None:
    """Verify train_lora.py OAS default, explicit --proud-gamma override, export_proud_adapter_npz, and OodEarlyAbortGuard."""
    tl = _load_train_lora_module()
    ap = tl.build_arg_parser()
    anchor_p = tmp_path / "anchors.json"
    anchor_p.write_text(json.dumps({"train": [[[1, 2, 3, 4], 2]]}), encoding="utf-8")
    base_cli = [
        "--pairs", str(tmp_path / "pairs.json"),
        "--adapter-dir", str(tmp_path / "adapters"),
        "--out-model-dir", str(tmp_path / "out"),
        "--anti-forgetting", "proud_clamped",
        "--clean-anchor-pairs", str(anchor_p),
        "--train-only",
    ]

    # 1. Omitting --proud-gamma defaults to fs-ciex OAS shrinkage!
    args_oas = ap.parse_args(base_cli)
    cfg_oas = tl.resolve_anti_forgetting_config(args_oas)
    assert cfg_oas["proud_shrinkage_mode"] == "oas"
    assert cfg_oas["proud_gamma"] is None

    # 2. Explicit --proud-gamma switches to fixed gamma mode cleanly!
    args_fix = ap.parse_args(base_cli + ["--proud-gamma", "0.025"])
    cfg_fix = tl.resolve_anti_forgetting_config(args_fix)
    assert cfg_fix["proud_shrinkage_mode"] == "fixed"
    assert cfg_fix["proud_gamma"] == pytest.approx(0.025)

    # 3. OodEarlyAbortGuard builder honors CLI flags and triggers abort on anchor loss spike
    args_ood = ap.parse_args(
        base_cli + ["--ood-early-abort", "--ood-max-anchor-loss-ratio", "1.25", "--ood-patience", "2"]
    )
    guard, ood_path = tl.build_ood_early_abort_guard(args_ood)
    assert isinstance(guard, OodEarlyAbortGuard)
    assert ood_path == anchor_p
    assert guard.check_step(0, anchor_loss=1.0).should_abort is False
    assert guard.check_step(1, anchor_loss=1.30).should_abort is False  # streak 1 < patience 2
    dec_abort = guard.check_step(2, anchor_loss=1.35)
    assert dec_abort.should_abort is True and "anchor_loss_ratio" in dec_abort.reason

    # 4. export_proud_adapter_npz saves trained B + P_fixed + target key + norm_clamp_ratio -> loadable by load_proud_adapter_npz!
    rng = np.random.default_rng(77)
    d, r = 32, 4
    col = CleanAnchorCovarianceCollector(d)
    col.update(rng.standard_normal((8, 6, d)))
    proud = compute_proud_basis_fp64(
        col.finalize(), rng.standard_normal((d, d)), rank=r, shrinkage_mode="oas", n_samples=col.num_sequences
    )
    adapter = StationaryProudClampedAdapter(proud["P"], d, norm_clamp_ratio=0.15)
    trained_b = (rng.standard_normal((d, r)) * 0.4).astype(np.float32)
    adapter.B = mx.array(trained_b, dtype=mx.float32)
    mx.eval(adapter.B)

    out_npz = tl.export_proud_adapter_npz(
        tmp_path / "adapters" / "proud_basis.npz",
        adapter,
        target_key="layers.3.mlp",
        adapter_id="trained_proud_v1",
        metadata={"shrinkage_mode": "oas", "oas_rho": proud["oas_rho"]},
    )
    loaded = load_proud_adapter_npz(out_npz)
    assert loaded.adapter_id == "trained_proud_v1"
    assert loaded.norm_clamp_ratio == pytest.approx(0.15)
    assert "layers.3.mlp" in loaded.p_fixed and "layers.3.mlp" in loaded.b_weights
    np.testing.assert_allclose(loaded.p_fixed["layers.3.mlp"], proud["P"], atol=1e-6)
    np.testing.assert_allclose(loaded.b_weights["layers.3.mlp"], trained_b, atol=1e-6)
    assert loaded.metadata["target_module_key"] == "layers.3.mlp"
    assert loaded.metadata["shrinkage_mode"] == "oas"


def test_qwen3_and_qwen4_engine_proud_batch_scope_and_thinking_bypass_cpu(tmp_path: Path) -> None:
    """Verify FastQwen3Engine and FastQwen4Engine activate PROUD on enable_thinking=False and 0-diff bypass on enable_thinking=True."""
    from fast_qwen3.engine import FastQwen3Engine, GenerationItem as Q3Item
    from fast_qwen4.engine import FastQwen4Engine, GenerationItem as Q4Item

    rng = np.random.default_rng(2026)
    d, r = 64, 8
    p_mat = rng.standard_normal((d, r)).astype(np.float32)
    b_mat = (rng.standard_normal((d, r)) * 0.5).astype(np.float32)
    x_probe = mx.array(rng.standard_normal((1, 2, d)).astype(np.float32), dtype=mx.bfloat16)

    npz_path = save_proud_adapter_npz(
        tmp_path / "engine_proud.npz",
        p_fixed={"l0_o_proj": p_mat},
        b_weights={"l0_o_proj": b_mat},
        adapter_id="engine_proud_v1",
        norm_clamp_ratio=0.15,
    )
    payload = load_proud_adapter_npz(npz_path)

    # --- 1. FastQwen3Engine generate() & generate_batch() ---
    q3_model = SimpleNamespace(layers=[{"o_proj": _make_q4_linear(d, d, seed=31)}])
    q3_base_out = np.asarray(q3_model.layers[0]["o_proj"](x_probe).astype(mx.float32))
    q3_observed: list[tuple[bool, np.ndarray]] = []

    q3_eng = FastQwen3Engine.__new__(FastQwen3Engine)
    q3_eng.model = q3_model  # type: ignore[assignment]
    q3_eng.proud_runtime = ProudAdapterRuntime(q3_model, payload)
    q3_eng._lock = threading.RLock()
    q3_eng.default_enable_thinking = False
    q3_eng.default_thinking_budget = 0
    q3_eng.default_max_b_slots = 4
    q3_eng.default_mode = "gpu"
    q3_eng._is_low_ram = False
    q3_eng._rolling_auto_host = False
    q3_eng.max_prefix_cache_entries = 0
    q3_eng._mlx_cache_limit_mb = 256
    q3_eng.prefix_tree = None
    q3_eng._memory_governor = SimpleNamespace(adapt=lambda bs, **_kw: SimpleNamespace(b_slots=bs))
    q3_eng.tokenizer = SimpleNamespace(
        encode_chat=lambda prompt, **_kw: [1, 2, 3],
        encode=lambda text, **_kw: [1, 2],
    )

    def _fake_q3_decode_single(*_a: Any, **_kw: Any) -> Q3Item:
        y = q3_eng.model.layers[0]["o_proj"](x_probe)
        mx.eval(y)
        q3_observed.append((bool(q3_eng.proud_runtime.is_merged), np.asarray(y.astype(mx.float32))))
        return Q3Item(
            text="ok",
            parsed=None,
            valid_json=False,
            valid_schema=False,
            finish_reason="stop",
            token_ids=[1],
            prompt_tokens=3,
            completion_tokens=1,
        )

    q3_eng._decode_single = _fake_q3_decode_single  # type: ignore[method-assign]

    # enable_thinking=False -> PROUD active during generate() & unwrapped after!
    q3_eng.generate("hello", enable_thinking=False, max_tokens=16)
    assert len(q3_observed) == 1
    assert q3_observed[0][0] is True
    assert float(np.max(np.abs(q3_observed[0][1] - q3_base_out))) > 1e-3
    assert q3_eng.proud_runtime.is_merged is False

    # enable_thinking=True -> PROUD strictly bypassed (0-diff)!
    q3_eng.generate("hello", enable_thinking=True, max_tokens=16)
    assert len(q3_observed) == 2
    assert q3_observed[1][0] is False
    np.testing.assert_array_equal(q3_observed[1][1], q3_base_out)
    assert q3_eng.proud_runtime.is_merged is False

    # generate_batch(enable_thinking=False) -> active; enable_thinking=True -> bypassed!
    q3_eng.generate_batch(["a"], enable_thinking=False, max_tokens=16)
    assert q3_observed[2][0] is True
    assert float(np.max(np.abs(q3_observed[2][1] - q3_base_out))) > 1e-3
    q3_eng.generate_batch(["a"], enable_thinking=True, max_tokens=16)
    assert q3_observed[3][0] is False
    np.testing.assert_array_equal(q3_observed[3][1], q3_base_out)

    # --- 2. FastQwen4Engine generate(), chat(), generate_batch() ---
    q4_model = SimpleNamespace(
        layers=[{"o_proj": _make_q4_linear(d, d, seed=41)}],
        config=SimpleNamespace(max_position_embeddings=2048, eos_id=2),
        sample_indices=None,
        can_use_fast_b1_decode=lambda _cache: False,
    )
    q4_base_out = np.asarray(q4_model.layers[0]["o_proj"](x_probe).astype(mx.float32))
    q4_observed: list[tuple[bool, np.ndarray]] = []

    q4_eng = FastQwen4Engine.__new__(FastQwen4Engine)
    q4_eng.model = q4_model  # type: ignore[assignment]
    q4_eng.proud_runtime = ProudAdapterRuntime(q4_model, payload)
    q4_eng._lock = threading.RLock()
    q4_eng._closed = False
    q4_eng.last_mtp_stats = None
    q4_eng.stop_ids = frozenset((2,))
    q4_eng.gdn_state_mode = "fp32"
    q4_eng._rolling_cache = {}
    q4_eng.tokenizer = SimpleNamespace(
        bos_token_id=1,
        eos_token_id=2,
        encode=lambda text, **_kw: [1, 2, 3],
        decode=lambda ids, **_kw: "ok",
        apply_chat_template=lambda msgs, **_kw: [1, 2, 3],
        parse_assistant_response_ids=lambda ids, **_kw: {"content": "ok", "reasoning": None, "tool_calls": []},
    )
    q4_eng._resolve_mtp_draft_k = lambda **_kw: 0  # type: ignore[method-assign]
    q4_eng._make_b1_cache = lambda cap, **_kw: SimpleNamespace(cap=cap)  # type: ignore[method-assign]

    def _fake_q4_prefill(_ids: Any, _cache: Any) -> mx.array:
        y = q4_eng.model.layers[0]["o_proj"](x_probe)
        mx.eval(y)
        q4_observed.append((bool(q4_eng.proud_runtime.is_merged), np.asarray(y.astype(mx.float32))))
        return y

    q4_eng._prefill = _fake_q4_prefill  # type: ignore[method-assign]
    q4_eng._choose = lambda *_a, **_kw: (2, None)  # type: ignore[method-assign]

    def _fake_q4_two_pass(*_a: Any, **_kw: Any) -> Q4Item:
        y = q4_eng.model.layers[0]["o_proj"](x_probe)
        mx.eval(y)
        q4_observed.append((bool(q4_eng.proud_runtime.is_merged), np.asarray(y.astype(mx.float32))))
        return Q4Item("ok", [2], "stop", None, prompt_tokens=3, completion_tokens=1)

    q4_eng._run_two_pass_chat_single = _fake_q4_two_pass  # type: ignore[method-assign]

    # generate(enable_thinking=False) -> active; generate(enable_thinking=True) -> 0-diff bypassed!
    q4_eng.generate("hello", enable_thinking=False, max_tokens=4, speculative=False)
    assert q4_observed[0][0] is True
    assert float(np.max(np.abs(q4_observed[0][1] - q4_base_out))) > 1e-3
    assert q4_eng.proud_runtime.is_merged is False

    q4_eng.generate("hello", enable_thinking=True, max_tokens=4, speculative=False)
    assert q4_observed[1][0] is False
    np.testing.assert_array_equal(q4_observed[1][1], q4_base_out)
    assert q4_eng.proud_runtime.is_merged is False

    # chat(enable_thinking=False) -> active; chat(enable_thinking=True) -> 0-diff bypassed!
    q4_eng.chat([{"role": "user", "content": "hi"}], enable_thinking=False, max_tokens=4, speculative=False)
    assert q4_observed[2][0] is True
    assert float(np.max(np.abs(q4_observed[2][1] - q4_base_out))) > 1e-3
    assert q4_eng.proud_runtime.is_merged is False

    q4_eng.chat([{"role": "user", "content": "hi"}], enable_thinking=True, max_tokens=64, speculative=False)
    assert q4_observed[3][0] is False
    np.testing.assert_array_equal(q4_observed[3][1], q4_base_out)
    assert q4_eng.proud_runtime.is_merged is False

    # generate_batch() via cached stub rolling engine: active on enable_thinking=False, bypassed on True!
    class _StubRolling:
        speculative = False

        def generate_batch(self, encoded_prompts: Any, **_kw: Any) -> Any:
            y = q4_eng.model.layers[0]["o_proj"](x_probe)
            mx.eval(y)
            q4_observed.append((bool(q4_eng.proud_runtime.is_merged), np.asarray(y.astype(mx.float32))))
            return SimpleNamespace(
                items=[Q4Item("ok", [2], "stop", None, prompt_tokens=len(encoded_prompts[0]), completion_tokens=1)],
                stats={},
            )

    q4_eng._rolling_cache[(1, "fp32")] = _StubRolling()
    q4_eng.generate_batch(["hi"], batch_size=1, enable_thinking=False, max_tokens=4, speculative=False)
    assert q4_observed[4][0] is True
    assert float(np.max(np.abs(q4_observed[4][1] - q4_base_out))) > 1e-3
    assert q4_eng.proud_runtime.is_merged is False

    q4_eng.generate_batch(["hi"], batch_size=1, enable_thinking=True, max_tokens=64, speculative=False)
    assert q4_observed[5][0] is False
    np.testing.assert_array_equal(q4_observed[5][1], q4_base_out)
    assert q4_eng.proud_runtime.is_merged is False


def test_load_playbook_runtime_gate_with_minimal_meta_json_cpu(tmp_path: Path) -> None:
    """Verify load_playbook_runtime_gate succeeds with minimal `.meta.json` omitting `target_keys` (uses DEFAULT_KV_SHARED_TARGET_KEYS)."""
    from fast_gemma4.playbook_compiler import (
        DEFAULT_KV_SHARED_TARGET_KEYS,
        PlaybookAdapterBundle,
        PlaybookCompileConfig,
        load_playbook_runtime_gate,
    )

    d = 16

    class _MockKVSharedModel:
        def __init__(self) -> None:
            self.num_layers = 4
            self.first_kv_shared = 2
            self.num_kv_shared = 2
            self.layers = [
                {
                    "is_shared": i >= 2,
                    "q_proj": nn.Linear(d, d, bias=False),
                    "o_proj": nn.Linear(d, d, bias=False),
                    "gate_up_proj": nn.Linear(d, 2 * d, bias=False),
                    "down_proj": nn.Linear(d, d, bias=False),
                }
                for i in range(4)
            ]

    model = _MockKVSharedModel()
    cfg = PlaybookCompileConfig(playbook_id="pb_min", rank=4, scale=1.0, layers_only_kv_shared=True)
    bundle = PlaybookAdapterBundle(model, config=cfg)
    for ov in bundle.overlays.values():
        ov.lora_b = mx.ones_like(ov.lora_b) * 0.02
    mx.eval(bundle.trainable_parameters())
    saved = bundle.save_adapter(tmp_path / "playbook_pb_min.safetensors")
    bundle.detach_from_model()

    # Overwrite `.meta.json` with a minimal JSON omitting `target_keys` (previously crashed due to `"down_proj"` fallback!)
    saved.with_suffix(".meta.json").write_text(
        json.dumps({"playbook_id": "pb_min", "rank": 4, "scale": 1.0}) + "\n",
        encoding="utf-8",
    )

    gate = load_playbook_runtime_gate(model, saved)
    assert gate.loaded_playbook_id == "pb_min"
    assert gate.bundle.config.target_keys == DEFAULT_KV_SHARED_TARGET_KEYS
    assert "down_proj" not in gate.bundle.config.target_keys

    # Verify thinking bypass and non-thinking merge/unmerge work cleanly
    dec_think = gate.apply_request_gate(playbook_id="pb_min", enable_thinking=True)
    assert dec_think.active is False
    gate.merge_for_batch(playbook_id="pb_min", enable_thinking=False)
    assert gate.is_merged is True
    gate.unmerge_after_batch()
    assert gate.is_merged is False
