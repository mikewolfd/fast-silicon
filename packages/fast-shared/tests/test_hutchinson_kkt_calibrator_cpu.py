"""CPU-only unit tests for `fs-2994` Forking-Token O(V) Hutchinson KKT Calibrator & Prop 9.1 Certifier."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_shared
from fast_shared.mixed_bit_calibrator import (
    DEFAULT_CALIBRATION_SEQUENCES,
    DEFAULT_FORK_THRESHOLD,
    build_hutchinson_cli_parser,
    calibrate_qwen3_hutchinson_kkt,
    certify_prop91_hellinger_chord,
    dequantize_linear_f32,
    group_range_var_f32,
    load_calibration_sequences,
    sharp_hellinger_c_h,
    solve_hutchinson_kkt_allocation,
    verify_output_hook_grad_parity,
)


class _ToyAttn(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def __call__(self, x: mx.array, cache=None) -> mx.array:
        return self.proj(x)


class _ToyGateUp:
    def __init__(self, gate: nn.Module, up: nn.Module) -> None:
        self.buckets = [gate, up]


class _ToySwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, *, use_buckets: bool = True, quantized: bool = False) -> None:
        super().__init__()
        g = nn.Linear(hidden, inter, bias=False)
        u = nn.Linear(hidden, inter, bias=False)
        d = nn.Linear(inter, hidden, bias=False)
        if quantized:
            g = nn.QuantizedLinear.from_linear(g, group_size=32, bits=4)
            u = nn.QuantizedLinear.from_linear(u, group_size=32, bits=4)
            d = nn.QuantizedLinear.from_linear(d, group_size=32, bits=4)
        self.use_buckets = use_buckets
        if use_buckets:
            self.gate_up = _ToyGateUp(g, u)
        else:
            self.gate_proj = g
            self.up_proj = u
        self.down_proj = d

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_buckets:
            g_out = self.gate_up.buckets[0](x)
            u_out = self.gate_up.buckets[1](x)
        else:
            g_out = self.gate_proj(x)
            u_out = self.up_proj(x)
        return self.down_proj(nn.silu(g_out) * u_out)


class _ToyLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        inter: int,
        *,
        is_linear: bool,
        use_buckets: bool = True,
        quantized: bool = False,
    ) -> None:
        super().__init__()
        self.is_linear = is_linear
        self.input_layernorm = nn.RMSNorm(hidden)
        self.post_attention_layernorm = nn.RMSNorm(hidden)
        if is_linear:
            self.linear_attn = _ToyAttn(hidden)
        else:
            self.self_attn = _ToyAttn(hidden)
        self.mlp = _ToySwiGLUMLP(hidden, inter, use_buckets=use_buckets, quantized=quantized)

    def __call__(self, h: mx.array, cache=None) -> mx.array:
        if self.is_linear:
            h = h + self.linear_attn(self.input_layernorm(h), cache)
        else:
            h = h + self.self_attn(self.input_layernorm(h), cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class _ToyHybridModel(nn.Module):
    def __init__(
        self,
        vocab: int = 12,
        hidden: int = 16,
        inter: int = 16,
        num_layers: int = 2,
        *,
        use_buckets: bool = True,
        quantized: bool = False,
        scale_layer0: float = 2.5,
    ) -> None:
        super().__init__()
        self.cfg = SimpleNamespace(hidden_size=hidden)
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = [
            _ToyLayer(
                hidden,
                inter,
                is_linear=(i % 2 == 0),
                use_buckets=use_buckets,
                quantized=quantized,
            )
            for i in range(num_layers)
        ]
        if not quantized and scale_layer0 != 1.0:
            # Make layer 0 weights visibly higher-sensitivity than later layers for ranking checks
            if use_buckets:
                self.layers[0].mlp.gate_up.buckets[0].weight = self.layers[0].mlp.gate_up.buckets[0].weight * scale_layer0
            else:
                self.layers[0].mlp.gate_proj.weight = self.layers[0].mlp.gate_proj.weight * scale_layer0
        self.norm = nn.RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward_hidden(self, ids: mx.array, cache=None) -> mx.array:
        h = self.embed_tokens(ids)
        for layer in self.layers:
            h = layer(h, cache)
        return self.norm(h)

    def project_logits(self, h: mx.array) -> mx.array:
        return self.lm_head(h)


def test_sharp_hellinger_c_h_properties() -> None:
    assert sharp_hellinger_c_h(0.0) == 1.0
    assert sharp_hellinger_c_h(1e-9) == 1.0
    c1 = sharp_hellinger_c_h(1.0)
    c4 = sharp_hellinger_c_h(4.0)
    c60 = sharp_hellinger_c_h(60.0)
    assert 1.0 < c1 < c4 < c60
    assert math.isclose(c60, 0.5 * (60.0 - 1.0), rel_tol=1e-12)
    # Sharp constant always sits strictly below naive linear 1 + 0.5 * omega for omega > 0
    for w in (0.1, 0.5, 2.0, 10.0, 30.0):
        assert sharp_hellinger_c_h(w) <= 1.0 + 0.5 * w
    with pytest.raises(ValueError, match="non-negative"):
        sharp_hellinger_c_h(-0.1)


def test_verify_output_hook_grad_parity_cpu() -> None:
    with mx.stream(mx.cpu):
        err = verify_output_hook_grad_parity(seed=2026)
        assert err <= 1e-5


def test_solve_hutchinson_kkt_allocation_uniform_and_heterogeneous() -> None:
    lambdas = np.array([10.0, 1.0, 5.0, 2.0, 8.0, 0.5, 3.0, 9.0], dtype=np.float64)
    kkt = solve_hutchinson_kkt_allocation(lambdas, target_bpw=3.25)
    assert kkt["k_layers_4b"] == 2
    assert kkt["layers_4b"] == [0, 7]
    assert kkt["achieved_discrete_bpw"] == pytest.approx(3.25)
    assert sum(kkt["continuous_bits"]) == pytest.approx(3.25 * len(lambdas), abs=1e-2)
    assert kkt["am_gm_theoretical_gain"] > 1.0
    assert kkt["pred_kl_ratio_u3_over_disc"] > 1.0
    assert kkt["pred_kl_ratio_u3_over_cont"] >= kkt["pred_kl_ratio_u3_over_disc"] - 1e-6

    # Heterogeneous layer costs delegate to exact 0-1 knapsack
    het = solve_hutchinson_kkt_allocation(
        [10.0, 20.0, 25.0, 5.0],
        target_bpw=3.5,
        layer_costs=[1, 2, 2, 1],
    )
    assert het["layers_4b"] == [0, 2]
    assert het["achieved_discrete_bpw"] == pytest.approx(3.5)


def test_load_calibration_sequences_formats(tmp_path: Path) -> None:
    # 1. Built-in fallback
    texts_bi, ids_bi = load_calibration_sequences(None, 5)
    assert len(texts_bi) == 5
    assert texts_bi[0] == DEFAULT_CALIBRATION_SEQUENCES[0]
    assert ids_bi[0] == "builtin_cot_00"

    # 2. Stratified MATH-500 JSONL
    math_path = tmp_path / "math500.jsonl"
    rows = [
        {"unique_id": f"m_{lv}_{i}", "level": lv, "problem": f"P {lv}.{i}", "solution": f"S {lv}.{i}", "answer": str(lv)}
        for lv in range(1, 6)
        for i in range(2)
    ]
    math_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    texts_m, ids_m = load_calibration_sequences(math_path, 5)
    assert ids_m == ["m_1_0", "m_2_0", "m_3_0", "m_4_0", "m_5_0"]
    assert "<think>" in texts_m[0] and "\\boxed{1}" in texts_m[0]

    # 3. Generic JSONL with explicit text_col
    gen_path = tmp_path / "generic.jsonl"
    gen_path.write_text('{"id": "a", "body": "hello"}\n{"id": "b", "body": "world"}\n', encoding="utf-8")
    texts_g, ids_g = load_calibration_sequences(gen_path, 2, text_col="body")
    assert texts_g == ["hello", "world"]
    assert ids_g == ["a", "b"]

    # 4. Plain text file
    txt_path = tmp_path / "lines.txt"
    txt_path.write_text("first line\n\nsecond line\n", encoding="utf-8")
    texts_t, ids_t = load_calibration_sequences(txt_path, 2)
    assert texts_t == ["first line", "second line"]
    assert ids_t == ["line_0000", "line_0001"]


def test_hutchinson_kkt_unbiased_against_exact_analytic_fisher_cpu() -> None:
    """Verify O(V) independent-Rademacher Hutchinson Fisher matches exact brute-force Fisher trace."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(123)
        model = _ToyHybridModel(vocab=10, hidden=16, inter=16, num_layers=2, use_buckets=False, quantized=False)
        mx.eval(model.parameters())  # guard: allow-eval
        ids_b = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
        group_size = 8

        # Brute-force exact Fisher trace for each MLP linear parameter under uniform mask (all tokens)
        B, T = int(ids_b.shape[0]), int(ids_b.shape[1])
        h_ref = model.forward_hidden(ids_b, None)
        z_ref = model.project_logits(h_ref).astype(mx.float32)  # guard: allow-fp32
        p_ref = mx.softmax(z_ref, axis=-1, precise=True)
        mx.eval(p_ref)  # guard: allow-eval
        p_np = np.asarray(p_ref, dtype=np.float64)

        exact_lam = np.zeros(2, dtype=np.float64)
        for l_idx in range(2):
            for attr in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(model.layers[l_idx].mlp, attr)
                w0 = dequantize_linear_f32(lin)
                d_grp = np.asarray(group_range_var_f32(w0, group_size=group_size), dtype=np.float64)

                # Collect d z_{b,t,c} / d W for every (b, t, c)
                for b_i in range(B):
                    for t_i in range(T):
                        grads_c = []
                        for c_i in range(10):
                            def _logit_scalar(w_in):
                                orig = lin.weight
                                lin.weight = w_in
                                try:
                                    zz = model.project_logits(model.forward_hidden(ids_b, None))
                                    return zz[b_i, t_i, c_i].astype(mx.float32)  # guard: allow-fp32
                                finally:
                                    lin.weight = orig

                            g_c = mx.grad(_logit_scalar)(w0)
                            mx.eval(g_c)  # guard: allow-eval
                            grads_c.append(np.asarray(g_c, dtype=np.float64))
                        g_arr = np.stack(grads_c, axis=0)  # [V, out, in]
                        probs = p_np[b_i, t_i]  # [V]
                        mean_g = np.tensordot(probs, g_arr, axes=(0, 0))
                        var_w = np.tensordot(probs, (g_arr - mean_g[None, :, :]) ** 2, axes=(0, 0))
                        var_grp = np.sum(var_w.reshape(w0.shape[0], -1, group_size), axis=-1)
                        exact_lam[l_idx] += (0.5 / float(B * T)) * float(np.sum(var_grp * d_grp))

        # Now run O(V) Rademacher Hutchinson with K=32 probes and verify convergence to exact_lam
        calib = calibrate_qwen3_hutchinson_kkt(
            model,
            [ids_b],
            use_fork_mask=False,
            k_probes=32,
            seed=2026,
            group_size=group_size,
        )
        est_lam = np.asarray(calib["lambda_mlp"], dtype=np.float64)
        assert calib["grad_parity_err"] <= 1e-5
        assert est_lam[0] > est_lam[1]
        assert exact_lam[0] > exact_lam[1]
        rel_err = np.abs(est_lam - exact_lam) / np.maximum(exact_lam, 1e-12)
        assert float(np.max(rel_err)) < 0.25, f"est={est_lam} vs exact={exact_lam}, rel_err={rel_err}"
    finally:
        mx.set_default_device(prev_dev)


def test_hutchinson_quantized_buckets_fork_mask_and_prop91_cpu() -> None:
    """Exercise QuantizedLinear buckets, forking mask fallback, env restore, and Prop 9.1 chord bound."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    os.environ["FAST_QWEN3_USE_GDN_METAL"] = "sentinel"
    try:
        mx.random.seed(99)
        model = _ToyHybridModel(vocab=16, hidden=32, inter=32, num_layers=2, use_buckets=True, quantized=True)
        mx.eval(model.parameters())  # guard: allow-eval
        ids_b = mx.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=mx.int32)

        # High fork threshold exercises top-20% fallback cleanly
        calib = calibrate_qwen3_hutchinson_kkt(
            model,
            [ids_b],
            fork_threshold=100.0,
            use_fork_mask=True,
            k_probes=2,
            seed=7,
            group_size=32,
        )
        assert os.environ.get("FAST_QWEN3_USE_GDN_METAL") == "sentinel"
        assert len(calib["lambda_mlp"]) == 2
        assert all(v > 0.0 for v in calib["lambda_mlp"])
        assert calib["mean_masked_tokens_per_seq"] == 1.0

        # Prop 9.1 Hellinger chord certification + exact module restoration
        orig_downs = [layer.mlp.down_proj for layer in model.layers]
        cert = certify_prop91_hellinger_chord(model, ids_b, bits_list=[2, 3, 4], group_size=32, seed=42)
        assert len(cert) == 3
        for row in cert:
            assert row["bound_holds_sharp"] is True
            assert row["bound_holds_h2"] is True
        for l_idx, orig_m in enumerate(orig_downs):
            assert model.layers[l_idx].mlp.down_proj is orig_m
    finally:
        os.environ.pop("FAST_QWEN3_USE_GDN_METAL", None)
        mx.set_default_device(prev_dev)


def test_public_exports_and_cli_parser() -> None:
    for sym in (
        "DEFAULT_FORK_THRESHOLD",
        "build_hutchinson_cli_parser",
        "calibrate_qwen3_hutchinson_kkt",
        "certify_prop91_hellinger_chord",
        "sharp_hellinger_c_h",
        "solve_hutchinson_kkt_allocation",
        "verify_output_hook_grad_parity",
    ):
        assert hasattr(fast_shared, sym)
        assert sym in fast_shared.__all__

    parser = build_hutchinson_cli_parser()
    ns = parser.parse_args(
        ["--model-dir", "mlx-community/Qwen3.5-4B-MLX-4bit", "--target-bpw", "3.25", "--verify-prop91"]
    )
    assert ns.model_dir == "mlx-community/Qwen3.5-4B-MLX-4bit"
    assert ns.target_bpw == pytest.approx(3.25)
    assert ns.fork_threshold == pytest.approx(DEFAULT_FORK_THRESHOLD)
    assert ns.verify_prop91 is True


def test_hutchinson_chunked_streaming_parity_and_no_full_ref_z_materialization_cpu() -> None:
    """Verify `fs-3mg8` streaming `chunk_tokens` calibration matches exact entropy/Fisher without full `ref_z`."""
    from fast_shared.chunked_head import chunked_token_entropies

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(505)
        model = _ToyHybridModel(vocab=32, hidden=16, inter=16, num_layers=2, use_buckets=False, quantized=False)
        mx.eval(model.parameters())  # guard: allow-eval
        ids_b = mx.array([[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]], dtype=mx.int32)

        # 1. Streaming `chunked_token_entropies` matches full-sequence FP32 entropy bit-for-bit across chunk sizes
        h_ref = model.forward_hidden(ids_b, None)
        z_full = model.project_logits(h_ref).astype(mx.float32)  # guard: allow-fp32
        log_p = z_full - mx.logsumexp(z_full, axis=-1, keepdims=True)
        ent_full = -mx.sum(mx.exp(log_p) * log_p, axis=-1)
        ent_c2 = chunked_token_entropies(model.lm_head, h_ref, chunk_size=2)
        ent_c7 = chunked_token_entropies(model.lm_head, h_ref, chunk_size=7)
        mx.eval(ent_full, ent_c2, ent_c7)  # guard: allow-eval
        assert float(mx.max(mx.abs(ent_full - ent_c2)).item()) <= 1e-6
        assert float(mx.max(mx.abs(ent_full - ent_c7)).item()) <= 1e-6

        # 2. Calibrator succeeds with small `chunk_tokens=3` while never calling full-batch `project_logits`
        orig_proj = model.project_logits
        proj_calls: list[int] = []

        def _spy_proj(h_in: mx.array) -> mx.array:
            proj_calls.append(int(h_in.size // h_in.shape[-1]))
            return orig_proj(h_in)

        model.project_logits = _spy_proj  # type: ignore[method-assign]
        calib = calibrate_qwen3_hutchinson_kkt(
            model,
            [ids_b],
            use_fork_mask=False,
            k_probes=4,
            seed=2026,
            group_size=8,
            chunk_tokens=3,
        )
        # Standard nn.Linear lm_head routes directly through chunked_head (zero full-batch project_logits calls)
        assert proj_calls == []
        assert calib["grad_parity_err"] <= 1e-5
        assert len(calib["lambda_mlp"]) == 2
        assert calib["lambda_mlp"][0] > calib["lambda_mlp"][1] > 0.0
    finally:
        mx.set_default_device(prev_dev)

