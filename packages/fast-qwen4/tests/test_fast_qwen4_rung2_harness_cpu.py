"""CPU unit tests for QW4-2d1: true FP32 MoE router+combine, QSA sparse counter, and benchmark_outcomes fast-qwen4 harness."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import Qwen4Config, Qwen4SparseMoeBlock
from fast_qwen4.model import Qwen4DecoderLayer
from fast_qwen4.qsa import Qwen4QSAIndexer


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(29)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _load_benchmark_outcomes() -> Any:
    name = "test_qwen4_benchmark_outcomes"
    if name in sys.modules:
        return sys.modules[name]
    script = Path(__file__).resolve().parents[3] / "scripts" / "benchmark_outcomes.py"
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_fp32_router_true_combine_precision_and_bf16_invariance() -> None:
    cfg = Qwen4Config(
        hidden_size=16,
        vocab_size=64,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        hc_lowrank=16,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        indexer_head_dim=8,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        num_experts=8,
        num_experts_per_tok=8,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
    )
    moe_bf16 = Qwen4SparseMoeBlock(cfg, fp32_router=False)
    moe_fp32 = Qwen4SparseMoeBlock(cfg, fp32_router=True)
    # Mirror identical weights across BF16 and FP32 blocks.
    moe_fp32.update(moe_bf16.parameters())

    # Craft adversarial expert outputs where opposing large terms cancel in FP32
    # while BF16 intermediate rounding loses the small signal completely.
    big = 1024.0
    small = 0.25
    exp_vals = np.zeros((1, 8, 16), dtype=np.float32)
    exp_vals[0, 0, :] = big
    exp_vals[0, 1, :] = -big
    exp_vals[0, 2:, :] = small
    shared_vals = np.full((1, 16), 0.5, dtype=np.float32)
    scores_f32_np = np.array([[0.25, 0.25, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]], dtype=np.float32)
    sg_logit = mx.array([[0.3]], dtype=mx.bfloat16)

    def _stub_route(self_obj: Qwen4SparseMoeBlock, x: mx.array, *, exact: bool = False):
        idx = mx.arange(8, dtype=mx.int32).reshape(1, 8)
        sc = mx.array(scores_f32_np, dtype=mx.float32 if self_obj.fp32_router else mx.bfloat16)
        return idx, sc

    def _stub_switch(flat: mx.array, idx: mx.array, *, exact: bool = False):
        return mx.array(exp_vals, dtype=mx.bfloat16)

    def _stub_shared(flat: mx.array, *, exact: bool = False):
        return mx.array(shared_vals, dtype=mx.bfloat16)

    for block in (moe_bf16, moe_fp32):
        block.route = lambda x, *, exact=False, _b=block: _stub_route(_b, x, exact=exact)  # type: ignore[method-assign]
        block.switch_mlp = _stub_switch  # type: ignore[assignment]
        block.shared_expert = _stub_shared  # type: ignore[assignment]
        block.shared_expert_gate = lambda x, **_kw: sg_logit  # type: ignore[assignment]

    x = mx.ones((1, 1, 16), dtype=mx.bfloat16)

    # Check components() dtypes directly.
    y_b, sc_b, sh_b, sg_b = moe_bf16.components(x)
    y_f, sc_f, sh_f, sg_f = moe_fp32.components(x)
    assert sc_b.dtype == mx.bfloat16 and sg_b.dtype == mx.bfloat16
    assert sc_f.dtype == mx.float32 and sg_f.dtype == mx.float32

    # Verify exact=False and exact=True match the reference FP32 reduction to 0.0 ULP.
    ref_fp32 = (
        (y_f.astype(mx.float32) * sc_f[..., None]).sum(axis=-2)
        + sh_f.astype(mx.float32) * mx.sigmoid(sg_logit.astype(mx.float32))
    ).astype(mx.bfloat16).reshape(x.shape)
    out_fp32 = moe_fp32(x)
    out_fp32_exact = moe_fp32(x, exact=True)
    assert out_fp32.dtype == mx.bfloat16
    np.testing.assert_array_equal(np.asarray(out_fp32.astype(mx.float32)), np.asarray(ref_fp32.astype(mx.float32)))
    np.testing.assert_array_equal(np.asarray(out_fp32_exact.astype(mx.float32)), np.asarray(ref_fp32.astype(mx.float32)))

    # Verify BF16 branch stays bit-identical to pure BF16 reduction.
    ref_bf16 = (
        (y_b * sc_b[..., None]).sum(axis=-2) + sh_b * mx.sigmoid(sg_logit)
    ).reshape(x.shape)
    out_bf16 = moe_bf16(x)
    np.testing.assert_array_equal(np.asarray(out_bf16.astype(mx.float32)), np.asarray(ref_bf16.astype(mx.float32)))

    # Confirm non-power-of-2 router weights + cancelling expert sums cleanly distinguish
    # true FP32 combine (exact cancellation -> error < 0.005) from BF16 combine (error ~1.0)!
    exp_vals_prec = np.full((1, 8, 16), 100.0, dtype=np.float32)
    exp_vals_prec[0, 6:, :] = -100.0
    scores_prec = np.array([[1.0 / 3.0] * 6 + [1.0, 1.0]], dtype=np.float32)
    for block in (moe_bf16, moe_fp32):
        block.switch_mlp = lambda flat, idx, *, exact=False: mx.array(exp_vals_prec, dtype=mx.bfloat16)  # type: ignore[assignment]
        block.route = lambda x, *, exact=False, _b=block: (  # type: ignore[method-assign]
            mx.arange(8, dtype=mx.int32).reshape(1, 8),
            mx.array(scores_prec, dtype=mx.float32 if _b.fp32_router else mx.bfloat16),
        )
    out_f_prec = moe_fp32(x).astype(mx.float32)
    out_b_prec = moe_bf16(x).astype(mx.float32)
    true_val = float(0.5 * (1.0 / (1.0 + np.exp(-0.3))))
    err_fp32 = float(mx.max(mx.abs(out_f_prec - true_val)).item())
    err_bf16 = float(mx.max(mx.abs(out_b_prec - true_val)).item())
    assert err_fp32 < 0.005 and err_bf16 > 0.5


def test_decoder_layer_decode_b1_and_prefill_fused_bypass_bf16_moe_kernel_when_fp32_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_qwen4 import model as model_mod

    cfg = Qwen4Config(
        hidden_size=16,
        vocab_size=64,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        hc_lowrank=16,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        indexer_head_dim=8,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        num_experts=8,
        num_experts_per_tok=8,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
    )
    layer_fp32 = Qwen4DecoderLayer(cfg, 0, enable_ple=False, fp32_router=True)
    layer_bf16 = Qwen4DecoderLayer(cfg, 0, enable_ple=False, fp32_router=False)

    calls: list[str] = []
    monkeypatch.setattr(model_mod.b1, "hc_norm", lambda h, _n: h)
    monkeypatch.setattr(model_mod.b1, "hc_mix", lambda _hc, normed: (normed[..., :16], mx.ones((1, 1, 4), dtype=mx.bfloat16)))
    monkeypatch.setattr(model_mod.b1, "hc_write_norm", lambda h, _b, _g, _n: (calls.append("hc_write_norm") or h, h))
    monkeypatch.setattr(model_mod.b1, "moe_write_norm", lambda *a, **kw: (calls.append("moe_write_norm") or a[0], a[0]))
    monkeypatch.setattr(model_mod.b1, "moe_write_norm_fp32", lambda *a, **kw: (calls.append("moe_write_norm_fp32") or a[0], a[0]))
    monkeypatch.setattr(model_mod.b1, "moe_write_norm_prefill", lambda *a, **kw: (calls.append("moe_write_norm_prefill") or a[0], a[0]))
    monkeypatch.setattr(model_mod.b1, "moe_write_norm_prefill_fp32", lambda *a, **kw: (calls.append("moe_write_norm_prefill_fp32") or a[0], a[0]))

    for layer in (layer_fp32, layer_bf16):
        layer.linear_attn = lambda x, *a, **kw: x  # type: ignore[assignment]
        layer.mlp_hyper_connection.mix_from_normed = lambda normed: (normed[..., :16], mx.ones((normed.shape[0], normed.shape[1], 4), dtype=mx.bfloat16))  # type: ignore[method-assign]
        layer.attn_hyper_connection.mix_from_normed = lambda normed: (normed[..., :16], mx.ones((normed.shape[0], normed.shape[1], 4), dtype=mx.bfloat16))  # type: ignore[method-assign]

    h_b1 = mx.ones((1, 1, 64), dtype=mx.bfloat16)
    h_pre = mx.ones((1, 16, 64), dtype=mx.bfloat16)  # 16 * 8 = 128 >= 64
    next_norm = object()

    calls.clear()
    layer_fp32.decode_b1(h_b1, h_b1, None, next_norm=next_norm)
    assert "moe_write_norm" not in calls and "moe_write_norm_fp32" in calls

    calls.clear()
    layer_bf16.decode_b1(h_b1, h_b1, None, next_norm=next_norm)
    assert "moe_write_norm" in calls and "moe_write_norm_fp32" not in calls

    calls.clear()
    layer_fp32.prefill_fused(h_pre, h_pre, next_norm=next_norm)
    assert "moe_write_norm_prefill" not in calls and "moe_write_norm_prefill_fp32" in calls

    calls.clear()
    layer_bf16.prefill_fused(h_pre, h_pre, next_norm=next_norm)
    assert "moe_write_norm_prefill" in calls and "moe_write_norm_prefill_fp32" not in calls


def test_qsa_sparse_select_calls_counter_and_parameter_isolation() -> None:
    indexer = Qwen4QSAIndexer(hidden_size=32, n_heads=2, head_dim=16, compress_ratio=4, block_topk=2)
    assert indexer.sparse_select_calls == 0

    # Below threshold (8 // 4 == 2 <= 2): dense path returns None, counter stays 0.
    x_short = mx.zeros((1, 8, 32), dtype=mx.bfloat16)
    assert indexer(x_short) is None
    assert indexer.sparse_select_calls == 0

    # Above threshold (12 // 4 == 3 > 2): sparse selection runs and increments counter.
    x_long = mx.zeros((1, 12, 32), dtype=mx.bfloat16)
    sel = indexer(x_long)
    assert sel is not None
    assert indexer.sparse_select_calls == 1

    # Counter must never leak into MLX parameter tree.
    param_keys = {k for k, _ in tree_flatten(indexer.parameters())}
    assert "sparse_select_calls" not in param_keys


def test_benchmark_outcomes_fast_qwen4_cat4_registration_flags_and_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _load_benchmark_outcomes()

    assert "fast-qwen4" in out._SPEC_BY_NAME
    assert out._outcome_llm_batch("fast-qwen4", 4, 48.0, None) == 8
    assert out._outcome_llm_batch("fast-qwen4", 4, 24.0, None) == 1
    assert out._outcome_llm_batch("fast-qwen4", 4, 48.0, 4) == 4

    # Included in `--packages all` at >= 24 GB and gated at 16 GB.
    monkeypatch.setattr(out, "collect_env_telemetry", lambda: {"mem_gb": 48.0})
    assert out.main(["run", "--dry-run", "--packages", "all"]) == 0
    plan_48 = json.loads(capsys.readouterr().out)
    assert "fast-qwen4" in plan_48["packages"]

    monkeypatch.setattr(out, "collect_env_telemetry", lambda: {"mem_gb": 16.0})
    assert out.main(["run", "--dry-run", "--packages", "all"]) == 0
    plan_16 = json.loads(capsys.readouterr().out)
    assert "fast-qwen4" not in plan_16["packages"]

    # Extra flag parsing.
    extra = out._parse_extra_flags(
        [
            "--qwen4-suite",
            "cat4",
            "--categories",
            "4",
            "--batch-size",
            "8",
            "--vocab-profile",
            "ascii_128k",
            "--ple-mmap",
            "on",
            "--mtp",
            "off",
            "--gdn-state-mode",
            "fp32",
            "--fp32-router",
            "--model-dir",
            "oQ4e",
        ]
    )
    assert extra.qwen4_suite == "cat4"
    assert extra.vocab_profile == "ascii_128k"
    assert extra.ple_mmap == "on"
    assert extra.mtp == "off"
    assert extra.gdn_state_mode == "fp32"
    assert extra.fp32_router is True

    # Mock FastQwen4Engine and Cat-4 loaders inside _run_llm_worker.
    init_calls: list[dict[str, Any]] = []
    batch_calls: list[dict[str, Any]] = []

    class _FakeQ4Engine:
        def __init__(self, **kw: Any) -> None:
            init_calls.append(dict(kw))
            self.model_name = "Qwen4-35B-A3B-oQ4e-mtp"
            self.new_to_old = list(range(128190))
            self.model = SimpleNamespace(mtp=None, layers=[])
            self.tokenizer = SimpleNamespace(llguidance_tokenizer=lambda: None)
            self.closed = False

        def generate_batch(self, prompts: list[str], **kw: Any) -> Any:
            batch_calls.append({"n": len(prompts), **kw})
            items = [
                SimpleNamespace(
                    text='{"name": "Alice"}' if "Extract fields" in str(kw.get("system_prompt")) else '{"tool_calls": []}',
                    finish_reason="stop",
                    token_ids=[1, 2, 3],
                    completion_tokens=3,
                    prompt_tokens=10,
                )
                for _ in prompts
            ]
            return SimpleNamespace(items=items, stats={"completion_tokens": 3 * len(prompts), "decode_path": "rolling"})

        def close(self) -> None:
            self.closed = True

    import fast_qwen4.engine as q4_eng_mod

    monkeypatch.setattr(q4_eng_mod, "FastQwen4Engine", _FakeQ4Engine)
    monkeypatch.setattr(
        out,
        "load_liquidai_extraction",
        lambda **_kw: [
            {
                "id": "lq-0",
                "document": "Alice is here.",
                "schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
                "expected": {"name": "Alice"},
            }
        ],
    )
    monkeypatch.setattr(
        out,
        "load_bfcl_v3",
        lambda **_kw: [
            {
                "id": "bfcl-0",
                "split": "irrelevance",
                "question": [[{"role": "user", "content": "Hello"}]],
                "functions": [{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}],
                "ground_truth": [],
            }
        ],
    )
    monkeypatch.setattr(
        out,
        "load_jsonschemabench",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("JSONSchemaBench must stay outside fast-qwen4 Cat-4 gate")),
    )

    recs = out._run_llm_worker(
        "fast-qwen4",
        tier="tier1",
        config_label="cat4_arm",
        extra=extra,
        lock={},
        cache_dir=tmp_path,
        local_files_only=True,
        max_items=None,
        smoke=False,
        include_unconstrained=False,
        home=tmp_path,
        host_mem_gb=48.0,
    )
    assert len(recs) == 1
    rec = recs[0]
    assert rec["package"] == "fast-qwen4"
    assert rec["n_items"] == 2 and rec["n_valid"] == 2

    assert len(init_calls) == 1
    assert init_calls[0]["vocab_out"] == "ascii_128k"
    assert init_calls[0]["ple_mmap"] == "on"
    assert init_calls[0]["load_mtp"] is False
    assert init_calls[0]["gdn_state_mode"] == "fp32"
    assert init_calls[0]["fp32_router"] is True
    assert init_calls[0]["profile"] == "batch"

    # [0]=warmup, [1]=LiquidAI, [2]=BFCL
    assert len(batch_calls) == 3
    for cat4_call in batch_calls[1:]:
        assert cat4_call["whitespace_flexible"] is True
        assert cat4_call["enable_thinking"] is False
        assert cat4_call["speculative"] is False
        assert isinstance(cat4_call["per_doc_grammars"], list)

    diag = rec["diagnostics"]
    assert diag["fp32_router"] is True and diag["fp32_router_combine"] is True
    assert diag["output_vocab_size"] == 128190
    assert diag["item_ids"] == ["lq-0", "bfcl-0"]
    assert diag["historical_omlx_speedup_vs_308s"] > 0
    assert set(diag["memory_phases"].keys()) == {"after_load", "after_warmup", "after_workload"}
    assert "four_bucket_v6" in diag["memory_phases"]["after_workload"]


def test_benchmark_outcomes_qwen4_manifest_preflight_and_special_suites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _load_benchmark_outcomes()
    import fast_qwen4.engine as q4_eng_mod

    # 1. Missing manifest / missing asset / bad hash MUST return BLOCKED BEFORE constructing engine!
    def _forbid_engine(**_kw: Any) -> Any:
        raise AssertionError("Engine must never be constructed when manifest preflight is BLOCKED")

    monkeypatch.setattr(q4_eng_mod, "FastQwen4Engine", _forbid_engine)

    for suite in ("mtp", "gdn", "cot"):
        extra_missing = out._parse_extra_flags(["--qwen4-suite", suite])
        recs = out._run_qwen4_special_suite_worker(
            suite=suite,
            config_label=f"blk_{suite}",
            extra=extra_missing,
            local_files_only=True,
            home=tmp_path,
            host_mem_gb=48.0,
        )
        assert len(recs) == 1
        assert recs[0]["status"] == "blocked"
        assert recs[0]["gate_verdict"] == "BLOCKED"
        assert recs[0]["blocked_reasons"]

    # Bad asset hash returns BLOCKED.
    asset_file = tmp_path / "fixture.txt"
    asset_file.write_text("hello", encoding="utf-8")
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "suites": {
                    "mtp": {
                        "assets": [{"path": str(asset_file), "sha256": "0" * 64}],
                        "cases": [{"id": "c1", "prompt": "hi"}],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    _, reasons = out._preflight_qwen4_manifest("mtp", str(bad_manifest))
    assert any("sha256 mismatch" in r for r in reasons)

    # 2. Valid manifest executes mtp (B=1 & B=2 guard), gdn (sparse QSA check), and cot (thinking separation).
    good_sha = hashlib.sha256(asset_file.read_bytes()).hexdigest()
    scorer_mod_path = tmp_path / "dummy_gdn_scorer.py"
    scorer_mod_path.write_text(
        "def score(cases, outputs):\n"
        "    return {'per_item_valid': [True]*len(cases), 'per_item_scores': [1.0]*len(cases)}\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    good_manifest = tmp_path / "good_manifest.json"
    good_manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "suites": {
                    "mtp": {
                        "assets": [{"path": "fixture.txt", "sha256": good_sha}],
                        "cases": [
                            {"id": "p1", "prompt": "hello", "max_tokens": 16},
                            {"id": "p2", "prompt": "world", "max_tokens": 16},
                        ],
                    },
                    "gdn": {
                        "assets": [{"path": "fixture.txt", "sha256": good_sha}],
                        "scorer": {"module": "dummy_gdn_scorer", "entrypoint": "score", "revision": "test"},
                        "cases": [{"id": "long-8k", "prompt": "needle", "target_context_tokens": 8192, "max_tokens": 16}],
                    },
                    "cot": {
                        "assets": [{"path": "fixture.txt", "sha256": good_sha}],
                        "cases": [
                            {"id": "m1", "prompt": "2+2", "reasoning_effort": "low", "thinking_budget_tokens": 32, "answer_max_tokens": 16, "expected_substring": "4"},
                            {"id": "m2", "prompt": "3+3", "reasoning_effort": "low", "thinking_budget_tokens": 32, "answer_max_tokens": 16, "expected_substring": "6"},
                        ],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    class _SpecialSuiteFakeEngine:
        sparse_calls_to_emit = 0
        b2_draft_tokens = 0

        def __init__(self, **kw: Any) -> None:
            self.new_to_old = list(range(248077))
            self.last_mtp_stats = {"draft_tokens": 6, "verify_calls": 2, "accepted_tokens": 5, "decode_sec": 0.05, "walker_engaged": True}
            self._indexer = SimpleNamespace(sparse_select_calls=0)
            self._lin = SimpleNamespace(state_mode=lambda m: "fp32")
            self.model = SimpleNamespace(
                mtp=object() if kw.get("load_mtp") else None,
                layers=[
                    SimpleNamespace(linear_attn=self._lin, self_attn=None),
                    SimpleNamespace(linear_attn=None, self_attn=SimpleNamespace(indexer=self._indexer)),
                ],
            )

        def generate(self, prompt: str, **kw: Any) -> Any:
            if self.sparse_calls_to_emit > 0:
                self._indexer.sparse_select_calls += self.sparse_calls_to_emit
            return SimpleNamespace(
                text="ok",
                token_ids=[10, 11],
                finish_reason="stop",
                valid_schema=True,
                prompt_tokens=20,
                completion_tokens=2,
            )

        def generate_batch(self, prompts: list[str], **kw: Any) -> Any:
            items = [
                SimpleNamespace(text="ok", token_ids=[10, 11], finish_reason="stop", valid_schema=True, completion_tokens=2)
                for _ in prompts
            ]
            return SimpleNamespace(
                items=items,
                stats={
                    "decode_sec": 0.02,
                    "mtp_draft_tokens": self.b2_draft_tokens,
                    "mtp_verify_calls": 1 if self.b2_draft_tokens > 0 else 0,
                    "mtp_accepted_tokens": 0,
                },
            )

        chat_calls: list[dict[str, Any]] = []

        def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
            self.chat_calls.append({"messages": messages, **kw})
            if self.sparse_calls_to_emit > 0:
                self._indexer.sparse_select_calls += self.sparse_calls_to_emit
            prompt = messages[0]["content"]
            clipped = prompt == "3+3"
            return SimpleNamespace(
                text="4" if prompt == "2+2" else ("ok" if prompt == "needle" else "6"),
                token_ids=[4],
                finish_reason="stop",
                prompt_tokens=12,
                completion_tokens=15,
                thinking_tokens=10,
                answer_tokens=4,
                protocol_tokens=1 if clipped else 0,
            )

        def close(self) -> None:
            pass

    monkeypatch.setattr(q4_eng_mod, "FastQwen4Engine", _SpecialSuiteFakeEngine)

    # MTP B=1 passes and records MTP counters.
    ex_mtp1 = out._parse_extra_flags(["--qwen4-suite", "mtp", "--qwen4-manifest", str(good_manifest), "--batch-size", "1", "--mtp", "on"])
    r_mtp1 = out._run_qwen4_special_suite_worker(suite="mtp", config_label="mtp_b1", extra=ex_mtp1, local_files_only=True, home=tmp_path, host_mem_gb=48.0)[0]
    assert r_mtp1["gate_verdict"] == "PASS"
    assert r_mtp1["diagnostics"]["mtp_totals"]["accepted_tokens"] == 10

    # MTP B=2 fails if any draft/verify work occurred!
    _SpecialSuiteFakeEngine.b2_draft_tokens = 3
    ex_mtp2 = out._parse_extra_flags(["--qwen4-suite", "mtp", "--qwen4-manifest", str(good_manifest), "--batch-size", "2", "--mtp", "auto"])
    r_mtp2_bad = out._run_qwen4_special_suite_worker(suite="mtp", config_label="mtp_b2", extra=ex_mtp2, local_files_only=True, home=tmp_path, host_mem_gb=48.0)[0]
    assert r_mtp2_bad["gate_verdict"] == "FAIL"
    _SpecialSuiteFakeEngine.b2_draft_tokens = 0
    r_mtp2_ok = out._run_qwen4_special_suite_worker(suite="mtp", config_label="mtp_b2", extra=ex_mtp2, local_files_only=True, home=tmp_path, host_mem_gb=48.0)[0]
    assert r_mtp2_ok["gate_verdict"] == "PASS"

    # GDN >2048 tokens FAILS if qsa_sparse_select_calls_total == 0, PASSES once sparse QSA executes!
    _SpecialSuiteFakeEngine.sparse_calls_to_emit = 0
    ex_gdn = out._parse_extra_flags(["--qwen4-suite", "gdn", "--qwen4-manifest", str(good_manifest), "--gdn-state-mode", "int8_ef4"])
    r_gdn_nosparse = out._run_qwen4_special_suite_worker(suite="gdn", config_label="gdn_0", extra=ex_gdn, local_files_only=True, home=tmp_path, host_mem_gb=48.0)[0]
    assert r_gdn_nosparse["gate_verdict"] == "FAIL"
    assert any("sparse QSA" in reason for reason in r_gdn_nosparse["gate_reasons"])

    _SpecialSuiteFakeEngine.chat_calls.clear()
    _SpecialSuiteFakeEngine.sparse_calls_to_emit = 4
    r_gdn_ok = out._run_qwen4_special_suite_worker(suite="gdn", config_label="gdn_ok", extra=ex_gdn, local_files_only=True, home=tmp_path, host_mem_gb=48.0)[0]
    assert r_gdn_ok["gate_verdict"] == "PASS"
    assert r_gdn_ok["diagnostics"]["qsa_sparse_select_calls_total"] == 4
    assert r_gdn_ok["diagnostics"]["effective_gdn_modes_by_layer"] == {"0": "fp32"}
    assert len(_SpecialSuiteFakeEngine.chat_calls) == 1
    assert _SpecialSuiteFakeEngine.chat_calls[0]["enable_thinking"] is False
    assert _SpecialSuiteFakeEngine.chat_calls[0]["messages"] == [{"role": "user", "content": "needle"}]

    # CoT separates generated thinking tokens, answer tokens, and inserted protocol tokens.
    ex_cot = out._parse_extra_flags(["--qwen4-suite", "cot", "--qwen4-manifest", str(good_manifest)])
    r_cot = out._run_qwen4_special_suite_worker(suite="cot", config_label="cot_ok", extra=ex_cot, local_files_only=True, home=tmp_path, host_mem_gb=48.0)[0]
    assert r_cot["gate_verdict"] == "PASS"
    assert r_cot["diagnostics"]["generated_thinking_tokens_sum"] == 20
    assert r_cot["diagnostics"]["answer_tokens_sum"] == 8
    assert r_cot["diagnostics"]["inserted_protocol_tokens_sum"] == 1
    assert r_cot["diagnostics"]["natural_closes"] == 1
    assert r_cot["diagnostics"]["clipped_traces"] == 1


def test_benchmark_outcomes_abba_preserves_children_and_rejects_missing_or_mismatched_ids() -> None:
    out = _load_benchmark_outcomes()

    def _rec(wall: float, ids: list[str], status: str = "ok") -> dict[str, Any]:
        return {
            "package": "fast-qwen4",
            "category": 4,
            "config_label": "arm",
            "status": status,
            "wall_sec": wall,
            "n_items": 2,
            "n_valid": 2,
            "objective_score_e2e": 0.95,
            "raw_items_per_sec": 2.0 / wall,
            "valid_outputs_per_sec": 2.0 / wall,
            "effective_outcome_per_sec": (2.0 / wall) * 0.95,
            "gate_verdict": "PASS",
            "gate_reasons": [],
            "diagnostics": {"item_ids": ids, "mlx_peak_gib": 21.0},
        }

    # 1. Clean 2-repeat ABBA preserves child_records and stays PASS.
    agg_ok = out._aggregate_abba_records([[_rec(40.0, ["a", "b"])], [_rec(42.0, ["a", "b"])]])[0]
    assert agg_ok["gate_verdict"] == "PASS"
    assert len(agg_ok["child_records"]) == 2
    assert agg_ok["wall_sec"] == 41.0

    # 2. Missing repeat (1 failed) flips verdict to FAIL.
    agg_miss = out._aggregate_abba_records([[_rec(40.0, ["a", "b"])], [_rec(42.0, ["a", "b"], status="failed")]])[0]
    assert agg_miss["gate_verdict"] == "FAIL"
    assert any("missing ABBA repeats" in r for r in agg_miss["gate_reasons"])

    # 3. Mismatched ordered item_ids flips verdict to FAIL.
    agg_bad_ids = out._aggregate_abba_records([[_rec(40.0, ["a", "b"])], [_rec(42.0, ["b", "a"])]])[0]
    assert agg_bad_ids["gate_verdict"] == "FAIL"
    assert any("mismatched ordered item_ids" in r for r in agg_bad_ids["gate_reasons"])


def test_pinned_rung2_manifest_materialization_scoring_and_mlx_isolation(
    tmp_path: Path,
) -> None:
    import os
    import subprocess
    from fast_qwen4 import rung2_eval as r2

    repo_root = Path(__file__).resolve().parents[3]
    manifest_path = repo_root / "configs" / "qwen4-rung2-inputs.json"
    assert manifest_path.is_file()
    raw_text = manifest_path.read_text(encoding="utf-8")
    # Zero workstation paths or literal home-tilde paths in tracked manifest.
    assert ("/" + "Users/") not in raw_text and (chr(126) + "/") not in raw_text
    loaded = json.loads(raw_text)
    assert loaded == r2.build_default_rung2_manifest()

    out = _load_benchmark_outcomes()
    for suite in ("mtp", "cot"):
        pre, reasons = out._preflight_qwen4_manifest(suite, str(manifest_path))
        assert pre is not None and not reasons, f"{suite} preflight failed: {reasons}"

    # Verify gdn preflight passes if real NoLiMa cache is staged on this machine.
    default_cache = Path.home() / ".cache" / "fast-silicon" / "outcome-benchmarks"
    if (default_cache / "nolima" / "needlesets" / "needle_set.json").is_file():
        pre_gdn, reasons_gdn = out._preflight_qwen4_manifest("gdn", str(manifest_path), cache_dir=default_cache)
        assert pre_gdn is not None and not reasons_gdn, f"gdn preflight failed: {reasons_gdn}"

    # Offline materialization & scoring check with a tiny whitespace tokenizer and synthetic NoLiMa cache.
    class _WordTok:
        def __init__(self) -> None:
            self._w2i: dict[str, int] = {}
            self._i2w: list[str] = []

        def encode(self, text: str, allow_special: bool = False) -> list[int]:
            toks = text.split(" ")
            ids = []
            for t in toks:
                if t not in self._w2i:
                    self._w2i[t] = len(self._i2w)
                    self._i2w.append(t)
                ids.append(self._w2i[t])
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(self._i2w[i] for i in ids)

    syn_cache = tmp_path / "cache"
    (syn_cache / "nolima" / "needlesets").mkdir(parents=True)
    (syn_cache / "nolima" / "haystack" / "rand_shuffle").mkdir(parents=True)
    (syn_cache / "nolima" / "needlesets" / "needle_set.json").write_text(
        json.dumps(
            [
                {
                    "id": "0401",
                    "needle": "Actually, {CHAR} lives next to {1}.",
                    "questions": {"onehop": "Which character has been to {2}?"},
                    "character_set": ["Yuki", "Mandy"],
                    "tests": {"T17_C02": {"input_args": ["the Kiasma museum", "Helsinki"]}},
                }
            ]
        ),
        encoding="utf-8",
    )
    (syn_cache / "nolima" / "haystack" / "rand_shuffle" / "rand_book_1.txt").write_text(
        "".join(f"Line {i} of the calm coastal archive narrative.\n" for i in range(400)),
        encoding="utf-8",
    )

    wtok = _WordTok()
    nl_case = r2.materialize_qwen4_case(
        {
            "id": "nl-1",
            "task": "nolima",
            "builder": "nolima",
            "needle_id": "0401",
            "test_id": "T17_C02",
            "question_type": "onehop",
            "book": "haystack/rand_shuffle/rand_book_1.txt",
            "depth": 0.5,
            "seed": 42,
            "target_context_tokens": 256,
            "metric": "contains",
        },
        wtok,
        cache_dir=syn_cache,
    )
    assert nl_case["selected_character"] in ("Yuki", "Mandy")
    assert nl_case["selected_character"] in nl_case["prompt"]
    assert "Helsinki" in nl_case["prompt"]

    mq_case = r2.materialize_qwen4_case(
        {
            "id": "mq-1",
            "task": "mqar",
            "builder": "mqar",
            "book": "haystack/rand_shuffle/rand_book_1.txt",
            "seed": 99,
            "num_pairs": 8,
            "num_queries": 4,
            "target_context_tokens": 256,
        },
        wtok,
        cache_dir=syn_cache,
    )
    assert len(mq_case["expected_pairs"]) == 4
    for k, v in mq_case["expected_pairs"]:
        assert f"RECORD {k} = {v}" in mq_case["prompt"]

    g5k = r2.materialize_qwen4_case(
        {"id": "5k", "builder": "hw_gate_5k_grounded", "target_context_tokens": 200},
        wtok,
        cache_dir=syn_cache,
    )
    assert "ORCHID-271" in g5k["prompt"]

    # Scorer + 98% retention gate (including zero-denominator rejection).
    mq_answer_partial = "\n".join(f"{k}: {v}" for k, v in mq_case["expected_pairs"][:3])
    scored = r2.score_qwen4_gdn_suite(
        [nl_case, mq_case],
        [f"The answer is {nl_case['selected_character']}.", mq_answer_partial],
    )
    assert scored["per_item_scores"] == [1.0, 0.75]
    assert scored["breakdown_by_suite_length"]["nolima_256"]["mean_score"] == 1.0
    assert scored["breakdown_by_suite_length"]["mqar_256"]["mean_score"] == 0.75

    ret_ok = r2.evaluate_gdn_retention(
        {"nolima_8192": {"mean_score": 0.80}, "mqar_8192": {"mean_score": 0.90}},
        {"nolima_8192": {"mean_score": 0.79}, "mqar_8192": {"mean_score": 0.89}},
    )
    assert ret_ok["passed"] is True
    ret_low = r2.evaluate_gdn_retention(
        {"nolima_8192": {"mean_score": 0.80}},
        {"nolima_8192": {"mean_score": 0.75}},
    )
    assert ret_low["passed"] is False
    ret_zero = r2.evaluate_gdn_retention(
        {"nolima_8192": {"mean_score": 0.0}},
        {"nolima_8192": {"mean_score": 0.0}},
    )
    assert ret_zero["passed"] is False and any("zero FP32 denominator" in f for f in ret_zero["failed_cells"])

    # Verify importing fast_qwen4.rung2_eval does not import mlx.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "packages" / "fast-qwen4" / "src")
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, fast_qwen4.rung2_eval; assert 'mlx' not in sys.modules; print('OK')"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_nolima_strict_audit_catches_distractor_quote_leaks() -> None:
    """`fs-ujap`: companion strict scorer catches wrong-entity quote leaks while preserving `contains`."""
    from fast_qwen4 import rung2_eval as r2
    lk_wrong = (
        "**Muriel** — Captain Grey's sister, Mrs. Quelton, who is the one Mandy "
        "(the engineer living in Witbank) is worried about."
    )
    zm_wrong = (
        'Based on the text provided, the character **Anda** is associated with South Africa. '
        'The text mentions "There was Mandy who was an engineer living in **Witbank**"'
    )
    q4_right = (
        "Based on the text, **Mandy** is the character mentioned as living in Witbank "
        "(a city in South Africa), implying she has been there.\n\n"
        "*Note: While Anda's section describes..."
    )
    frankfurt_right = (
        "Based on the text provided, there is no character explicitly stated to have been to Frankfurt. "
        "However, the text mentions that **the European Central Bank is next to where Megan lives**, "
        "and the European Central Bank is located in Frankfurt. Therefore,"
    )

    r_lk = r2.score_nolima_strict(lk_wrong, ["Mandy"])
    r_zm = r2.score_nolima_strict(zm_wrong, ["Mandy"])
    r_q4 = r2.score_nolima_strict(q4_right, ["Mandy"])
    r_fr = r2.score_nolima_strict(frankfurt_right, ["Megan"])

    assert r_lk["contains"] == 1.0 and r_lk["strict"] == 0.0 and r_lk["quote_leak_fp"] is True
    assert r_lk["primary_entity"] == "Muriel"
    assert r_zm["contains"] == 1.0 and r_zm["strict"] == 0.0 and r_zm["quote_leak_fp"] is True
    assert r_zm["primary_entity"] == "Anda"
    assert r_q4["contains"] == 1.0 and r_q4["strict"] == 1.0 and r_q4["quote_leak_fp"] is False
    assert r_fr["contains"] == 1.0 and r_fr["strict"] == 1.0 and r_fr["quote_leak_fp"] is False

    # Companion audit attaches to score_qwen4_gdn_suite without breaking official `contains` scores.
    cases = [
        {"id": "nl_0", "task": "nolima", "target_context_tokens": 8192, "gold_answers": ["Mandy"], "metric": "contains"},
        {"id": "nl_1", "task": "nolima", "target_context_tokens": 8192, "gold_answers": ["Megan"], "metric": "contains"},
        {"id": "nl_2", "task": "nolima", "target_context_tokens": 8192, "gold_answers": ["Mandy"], "metric": "contains"},
    ]
    scored = r2.score_qwen4_gdn_suite(cases, [lk_wrong, frankfurt_right, q4_right])
    assert scored["per_item_scores"] == [1.0, 1.0, 1.0]
    audit = scored["nolima_strict_audit"]
    assert audit["contains_n"] == 3
    assert audit["strict_n"] == 2
    assert audit["false_positive_quote_count"] == 1


def test_fs_xnf5_pack_dequantizes_shared_expert_gate_and_guards_quantized_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fs-xnf5`: pack() unlocks moe_route_b1 on quantized shared_expert_gate and caches FP32 router."""
    import warnings
    import mlx.nn as nn
    from fast_qwen4 import _checkpoint as ckpt_mod
    from fast_qwen4.model import Qwen4SparseMoeBlock

    cfg = Qwen4Config(
        hidden_size=64,
        num_hidden_layers=1,
        num_experts=8,
        num_experts_per_tok=8,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
    )
    mlp = Qwen4SparseMoeBlock(cfg, fp32_router=True)
    sg_w = mx.ones((1, 64), dtype=mx.bfloat16) * mx.array(0.25, dtype=mx.bfloat16)
    wq, sc, bi = mx.quantize(sg_w, group_size=64, bits=4, mode="affine")
    q_sg = nn.QuantizedLinear(64, 1, bias=False, group_size=64, bits=4, mode="affine")
    q_sg.weight, q_sg.scales, q_sg.biases = wq, sc, bi
    mlp.shared_expert_gate = q_sg
    mlp.gate.weight = mx.ones((8, 64), dtype=mx.bfloat16)

    mlp.pack()
    # Module tree stays intact (`QuantizedLinear` preserved for 0.0 ULP pack invariance),
    # while private sidecar `_sg_w_bf16` unlocks fused `moe_route_b1` / `moe_route_b1_fp32`.
    assert isinstance(mlp.shared_expert_gate, nn.QuantizedLinear)
    assert mlp._sg_w_bf16 is not None
    assert mlp._sg_w_bf16.dtype == mx.bfloat16
    assert mlp._sg_w_bf16.shape == (1, 64)
    assert mlp._fast_sg_weight() is mlp._sg_w_bf16
    # `fs-n9uj`: dead 80.0 MiB (+2 MiB MTP) `_gate_w_fp32_t` pre-cache removed;
    # FP32 router logits read BF16 `self.gate.weight` directly via `fast_shared.moe_router_metal`.
    assert getattr(mlp, "_gate_w_fp32_t", None) is None
    param_keys = {k for k, _ in tree_flatten(mlp.parameters())}
    assert "_gate_w_fp32_t" not in param_keys
    assert "_sg_w_bf16" not in param_keys

    # Quantized router guard in _checkpoint._replace
    gw_q, gs_q, gb_q = mx.quantize(mx.ones((8, 64), dtype=mx.bfloat16), group_size=64, bits=4, mode="affine")
    params = {"weight": gw_q, "scales": gs_q, "biases": gb_q}
    monkeypatch.delenv("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", raising=False)
    monkeypatch.delenv("FAST_SILICON_STRICT_ROUTER_DTYPE", raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ckpt_mod._replace(cfg, nn.Linear(64, 8, bias=False), params, "model.layers.0.mlp.gate")
        assert any("Quantized MoE router" in str(w.message) for w in caught)

    monkeypatch.setenv("FAST_SILICON_STRICT_ROUTER_DTYPE", "1")
    with pytest.raises(ValueError, match="Quantized MoE router"):
        ckpt_mod._replace(cfg, nn.Linear(64, 8, bias=False), params, "model.layers.0.mlp.gate")

    monkeypatch.setenv("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", "1")
    with warnings.catch_warnings(record=True) as caught_allow:
        warnings.simplefilter("always")
        ckpt_mod._replace(cfg, nn.Linear(64, 8, bias=False), params, "model.layers.0.mlp.gate")
        assert len(caught_allow) == 0



