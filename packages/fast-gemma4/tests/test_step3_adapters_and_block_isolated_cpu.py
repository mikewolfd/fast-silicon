"""Pure-CPU tests for Step 3 wiring (`fs-bdfx` + `fs-lscu` + `fast_gemma4.kie`)."""

from __future__ import annotations

from pathlib import Path
import types
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)

from fast_gemma4.cli import build_parser as build_gemma4_parser
from fast_gemma4.engine import FastGemma4Engine
from fast_gemma4.playbook_compiler import (
    PlaybookAdapterBundle,
    PlaybookAdapterRuntimeGate,
    PlaybookCompileConfig,
    load_playbook_runtime_gate,
)
from fast_qwen3.cli import build_parser as build_qwen3_parser
from fast_qwen4.cli import build_parser as build_qwen4_parser
from fast_shared.subspace_adapter import (
    OodEarlyAbortGuard,
    OodForgettingAbortError,
    ProudAdapterRuntime,
    load_proud_adapter_npz,
    save_proud_adapter_npz,
)


class _TinyLinearModel:
    def __init__(self, n_layers: int = 4, d: int = 16) -> None:
        self.num_layers = n_layers
        self.first_kv_shared = 2
        self.num_kv_shared = 2
        self.layers = [
            {"o_proj": nn.Linear(d, d, bias=False), "down_proj": nn.Linear(d, d, bias=False)}
            for _ in range(n_layers)
        ]


def test_proud_basis_npz_roundtrip_and_zero_ulp_reversible_batch_merge(tmp_path: Path) -> None:
    """Verify save/load proud_basis.npz + ProudAdapterRuntime.batch_scope restores 0-ULP original weights."""
    rng = np.random.default_rng(123)
    d, r = 16, 4
    p_mat = rng.standard_normal((d, r)).astype(np.float32)
    b_mat = (rng.standard_normal((d, r)) * 0.05).astype(np.float32)
    npz_path = save_proud_adapter_npz(
        tmp_path / "proud_basis.npz",
        p_fixed={"l2_o_proj": p_mat},
        b_weights={"l2_o_proj": b_mat},
        adapter_id="legal_v1",
    )

    payload = load_proud_adapter_npz(npz_path)
    assert payload.adapter_id == "legal_v1"
    assert np.allclose(payload.deltas["l2_o_proj"], b_mat @ p_mat.T, atol=1e-6)

    model = _TinyLinearModel(n_layers=4, d=d)
    w_before = np.array(model.layers[2]["o_proj"].weight, copy=True)
    rt = ProudAdapterRuntime(model, payload)
    with rt.batch_scope(enabled=True) as n_merged:
        assert n_merged == 1
        assert rt.is_merged is True
        w_during = np.array(model.layers[2]["o_proj"].weight, copy=True)
        assert float(np.max(np.abs(w_during - w_before))) > 1e-4
    assert rt.is_merged is False
    w_after = np.array(model.layers[2]["o_proj"].weight, copy=True)
    assert np.array_equal(w_after, w_before)


def test_ood_early_abort_guard_triggers_on_ood_drop_and_anchor_loss_spike() -> None:
    """Verify unified OodEarlyAbortGuard catches both OOD accuracy drops and anchor-replay loss spikes."""
    guard = OodEarlyAbortGuard(baseline_ood_score=0.80, max_ood_drop=0.03, patience=1, raise_on_abort=True)
    d1 = guard.check_step(1, ood_score=0.78)
    assert d1.should_abort is False
    with pytest.raises(OodForgettingAbortError):
        guard.check_step(2, ood_score=0.74)

    g_loss = OodEarlyAbortGuard(baseline_anchor_loss=1.0, max_anchor_loss_ratio=1.30, patience=2)
    assert g_loss.check_step(1, anchor_loss=1.40).should_abort is False  # streak 1 < patience 2
    d2 = g_loss.check_step(2, anchor_loss=1.45)
    assert d2.should_abort is True and "anchor_loss_ratio" in d2.reason


def test_playbook_runtime_gate_load_and_engine_batch_scope_zero_ood_drift(tmp_path: Path) -> None:
    """Verify load_playbook_runtime_gate + FastGemma4Engine batch merge/unmerge & thinking hard-bypass."""
    model = _TinyLinearModel(n_layers=4, d=16)
    cfg = PlaybookCompileConfig(playbook_id="pb_contracts", rank=4, target_keys=("o_proj",), layers_only_kv_shared=True)
    bundle = PlaybookAdapterBundle(model, config=cfg)
    # Give non-zero B weights so merge changes weights measurably
    for ov in bundle.overlays.values():
        ov.lora_b = mx.ones_like(ov.lora_b) * 0.05
    mx.eval(bundle.trainable_parameters())
    saved = bundle.save_adapter(tmp_path / "playbook_pb_contracts.safetensors")
    bundle.detach_from_model()

    w_orig = np.array(model.layers[2]["o_proj"].weight, copy=True)
    gate = load_playbook_runtime_gate(model, saved)
    assert gate.loaded_playbook_id == "pb_contracts"

    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.model = model  # type: ignore[assignment]
    eng.playbook_gate = gate
    eng.default_playbook_id = "pb_contracts"
    eng.proud_runtime = None

    # 1. Hard-bypass on enable_thinking=True
    pb, pr = eng._enter_batch_adapters(playbook_id="pb_contracts", enable_thinking=True, use_proud_adapter=True)
    assert gate.is_active is False and gate.is_merged is False
    eng._exit_batch_adapters(pb, pr)

    # 2. Active reversible merge on matched playbook + nothink, then exact 0-ULP unmerge
    pb, pr = eng._enter_batch_adapters(playbook_id="pb_contracts", enable_thinking=False, use_proud_adapter=True)
    assert gate.is_merged is True
    w_merged = np.array(model.layers[2]["o_proj"].weight, copy=True)
    assert float(np.max(np.abs(w_merged - w_orig))) > 1e-4
    eng._exit_batch_adapters(pb, pr)
    assert gate.is_merged is False and gate.is_active is False
    x_probe = mx.array(np.random.default_rng(7).standard_normal((2, 16)).astype(np.float32))
    y_after = np.array(model.layers[2]["o_proj"](x_probe))
    y_ref = np.array(x_probe @ mx.array(w_orig).T)
    assert np.allclose(y_after, y_ref, atol=1e-6)


def test_step3_cli_flags_and_kie_prompt_wiring() -> None:
    """Verify --playbook-adapter/--playbook-id/--proud-basis/--transcript/multi-question across sibling CLIs."""
    g_gen = build_gemma4_parser().parse_args(
        [
            "generate",
            "--playbook-adapter",
            "pb.safetensors",
            "--playbook-id",
            "pb1",
            "--proud-basis",
            "proud.npz",
            "--transcript",
            "Amount: $12.34",
            "Extract total",
        ]
    )
    assert g_gen.playbook_adapter == "pb.safetensors"
    assert g_gen.playbook_id == "pb1"
    assert g_gen.proud_basis == "proud.npz"
    assert g_gen.transcript == "Amount: $12.34"

    g_mq = build_gemma4_parser().parse_args(
        ["multi-question", "--document", "Doc text", "--question", "Q1?", "--question", "Q2?"]
    )
    assert g_mq.questions == ["Q1?", "Q2?"]

    assert build_qwen3_parser().parse_args(["generate", "--proud-basis", "p.npz", "hi"]).proud_basis == "p.npz"
    assert build_qwen4_parser().parse_args(["generate", "--proud-basis", "p.npz", "hi"]).proud_basis == "p.npz"

    # Verify FastGemma4Engine.extract_kie wires fast_gemma4.kie.build_joint_kie_prompt
    captured: dict[str, Any] = {}
    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.generate = lambda prompt, **kw: captured.update({"prompt": prompt, "kw": kw}) or "OK"  # type: ignore[method-assign]
    out = eng.extract_kie("Extract invoice total", ["img.png"], transcript="Total: $42.00")
    assert out == "OK"
    assert "Total: $42.00" in captured["prompt"] and "Extract invoice total" in captured["prompt"]


def test_lora_accel_chunked_softcap_ce_loss_custom_vjp_parity_cpu() -> None:
    """Verify `fs-3mg8` `lora_accel.chunked_softcap_ce_loss` routes through single-pass `@mx.custom_function`."""
    from fast_gemma4.lora_accel import chunked_softcap_ce_loss

    mx.random.seed(909)
    n_ans, d_dim, v_dim = 45, 64, 128
    h = (mx.random.normal((n_ans, d_dim)) * 0.4).astype(mx.float32)  # guard: allow-fp32
    y = mx.random.randint(0, v_dim, (n_ans,)).astype(mx.int32)
    weights = mx.array(np.linspace(0.5, 1.5, n_ans, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    weights = weights / mx.sum(weights)

    emb = nn.Embedding(v_dim, d_dim)
    emb.weight = (mx.random.normal((v_dim, d_dim)) * 0.08).astype(mx.float32)  # guard: allow-fp32
    w_cap = mx.array(emb.weight)
    mx.eval(h, y, weights, emb.weight, w_cap)

    for head_fn in (emb.as_linear, lambda x: x @ w_cap.T):
        for softcap in (30.0, None):
            for tw in (None, weights):
                def _ref(hx: mx.array) -> mx.array:
                    z = head_fn(hx).astype(mx.float32)  # guard: allow-fp32
                    if softcap is not None:
                        z = mx.tanh(z * (1.0 / softcap)) * softcap
                    if tw is not None:
                        return mx.sum(nn.losses.cross_entropy(z, y, reduction="none") * tw)
                    return nn.losses.cross_entropy(z, y, reduction="mean")

                v_ref, g_ref = mx.value_and_grad(_ref)(h)
                v_got, g_got = mx.value_and_grad(
                    lambda hx: chunked_softcap_ce_loss(
                        head_fn, hx, y, softcap=softcap, token_weights=tw, chunk_size=16, compiled=True
                    )
                )(h)
                mx.eval(v_ref, g_ref, v_got, g_got)
                assert abs(float(v_ref.item()) - float(v_got.item())) <= 1e-5
                assert float(mx.max(mx.abs(g_ref - g_got)).item()) <= 1e-5

