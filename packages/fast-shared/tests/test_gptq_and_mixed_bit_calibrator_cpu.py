"""CPU-only unit tests for `fs-hmvo` (`gptq_mlx_packer` + `mixed_bit_calibrator`) & `fs-ujap` allocation."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.gptq_mlx_packer import (
    compute_gptq_cholesky_hinv,
    compute_mixquant_qep_target,
    pack_q_int_mlx,
    pack_q_int_u32,
    quantize_gptq_linear,
    quantize_model_gptq_sequential,
    unpack_q_int_u32,
)
from fast_shared.mixed_bit_calibrator import (
    allocate_moe_zipf_kkt,
    assert_fp32_calibration_hooks,
    knapsack_01_layers,
    score_layers_empirical_kkt,
)


@pytest.mark.parametrize("bits", [3, 4, 8])
@pytest.mark.parametrize("group_size", [32, 64])
def test_bit_exact_pack_unpack_and_mlx_dequant_parity(bits: int, group_size: int) -> None:
    rng = np.random.default_rng(100 + bits * 10 + group_size)
    out_f, in_f = 16, 128
    maxq = (1 << bits) - 1
    q_int = rng.integers(0, maxq + 1, size=(out_f, in_f), dtype=np.uint32)
    packed = pack_q_int_u32(q_int, bits=bits)
    unpacked = unpack_q_int_u32(packed, bits=bits)
    assert np.array_equal(q_int, unpacked)

    scales = mx.array(rng.uniform(0.01, 0.2, (out_f, in_f // group_size)).astype(np.float32)).astype(mx.bfloat16)
    biases = mx.array(rng.uniform(-1.0, 0.5, (out_f, in_f // group_size)).astype(np.float32)).astype(mx.bfloat16)
    ql = pack_q_int_mlx(
        q_int,
        np.asarray(scales.astype(mx.float32)),
        np.asarray(biases.astype(mx.float32)),
        bits=bits,
        group_size=group_size,
        act_dtype=mx.bfloat16,
    )
    deq = mx.dequantize(
        ql.weight,
        ql.scales.astype(mx.float32),
        ql.biases.astype(mx.float32),
        group_size=group_size,
        bits=bits,
        mode="affine",
        dtype=mx.float32,
    )
    mx.eval(deq, ql.scales, ql.biases)
    s_np = np.asarray(ql.scales.astype(mx.float32))[:, :, None]
    b_np = np.asarray(ql.biases.astype(mx.float32))[:, :, None]
    expected = (q_int.reshape(out_f, in_f // group_size, group_size).astype(np.float32) * s_np + b_np).reshape(
        out_f, in_f
    )
    assert float(np.max(np.abs(np.asarray(deq) - expected))) == 0.0


def test_gptq_beats_rtn_with_zero_repack_err_and_drq_damping() -> None:
    rng = np.random.default_rng(2026)
    out_f, in_f = 32, 128
    z = rng.normal(0.0, 1.0, (256, in_f)).astype(np.float32)
    x = z.copy()
    x[:, 1::2] = 0.85 * z[:, 0::2] + 0.15 * z[:, 1::2]

    w_mx = mx.array(rng.normal(0.0, 0.08, (out_f, in_f)).astype(np.float32)).astype(mx.bfloat16)
    w_orig = np.asarray(w_mx.astype(mx.float32))

    # RTN baseline
    rw, rs, rb = mx.quantize(w_mx, group_size=64, bits=3, mode="affine")
    w_rtn = np.asarray(
        mx.dequantize(rw, rs.astype(mx.float32), rb.astype(mx.float32), group_size=64, bits=3, mode="affine", dtype=mx.float32)
    )
    rtn_mse = float(np.mean(((w_rtn - w_orig) @ x.T) ** 2))

    # Bit-exact GPTQ + DRQ damping
    q_lin, stats = quantize_gptq_linear(w_orig, x, bits=3, group_size=64, act_dtype=mx.bfloat16, drq_beta=0.05)
    w_gptq = np.asarray(
        mx.dequantize(
            q_lin.weight,
            q_lin.scales.astype(mx.float32),
            q_lin.biases.astype(mx.float32),
            group_size=64,
            bits=3,
            mode="affine",
            dtype=mx.float32,
        )
    )
    gptq_mse = float(np.mean(((w_gptq - w_orig) @ x.T) ** 2))

    assert stats["repack_max_err"] == 0.0
    assert stats["used_rtn_fallback"] is False
    assert gptq_mse < rtn_mse * 0.75

    # Zero-activation dead columns -> progressive Cholesky handles cleanly without NaN
    x_zero = np.zeros((16, 32), dtype=np.float32)
    u_zero, dead = compute_gptq_cholesky_hinv(x_zero)
    assert np.all(np.isfinite(u_zero))
    assert bool(dead.all())


def test_calibrator_fp32_guard_knapsack_and_duorate_alloc() -> None:
    with pytest.raises(TypeError, match="float32"):
        assert_fp32_calibration_hooks([mx.zeros((4,), dtype=mx.bfloat16)], context="test")
    assert_fp32_calibration_hooks([mx.zeros((4,), dtype=mx.float32)], context="test")

    # 0-1 Knapsack solves non-uniform KV-sharing layer costs (Gemma-4 L5..14 style)
    scores = [10.0, 20.0, 25.0, 5.0]
    costs = [1, 2, 2, 1]
    chosen = knapsack_01_layers(scores, costs, budget=3)
    assert chosen == [0, 2]

    # Empirical ||dW X||_F^2 scoring + knapsack
    kkt = score_layers_empirical_kkt(
        [2.0, 5.0, 1.0],
        [1, 2, 1],
        budget_units=2,
        empirical_mse_delta=[1.0, 3.0, 0.5],
    )
    assert kkt["selected_layers"] == [1]
    assert kkt["values"] == pytest.approx([2.0, 15.0, 0.5])

    # DuoRate MoE allocation: median imputation + L24-25 cold floor + RTAQ reserve
    rng = np.random.default_rng(7)
    l_count, e_count = 4, 16
    kl_l = np.array([1.0, 2.0, 5.0, 4.0], dtype=np.float64)
    pi_le = rng.uniform(0.01, 0.2, (l_count, e_count))
    pi_le[0, :4] = 0.0  # unvisited experts -> median imputation must keep nonzero score
    exp_d = np.ones((l_count, e_count), dtype=np.float64)
    rtaq = np.zeros((l_count, e_count), dtype=bool)
    rtaq[3, 15] = True

    alloc_storage = allocate_moe_zipf_kkt(
        pi_le,
        kl_l,
        exp_d,
        total_hot_slots=24,
        budget_regime="storage",
        pi_gamma=0.5,
        force_full_layers=[2],
        rtaq_reserve_mask=rtaq,
    )
    assert int(alloc_storage["n_hot"].sum()) == 24
    assert int(alloc_storage["n_hot"][2]) == e_count
    assert int(alloc_storage["old_to_new"][3, 15]) < int(alloc_storage["n_hot"][3])

    alloc_read = allocate_moe_zipf_kkt(
        pi_le,
        kl_l,
        exp_d,
        total_hot_slots=24,
        budget_regime="decode_read",
        force_full_layers=[2],
        rtaq_reserve_mask=rtaq,
    )
    assert int(alloc_read["n_hot"].sum()) == 24
    assert int(alloc_read["n_hot"][2]) == e_count
    assert int(alloc_read["old_to_new"][3, 15]) < int(alloc_read["n_hot"][3])


def test_mixquant_qep_target_and_sequential_propagation_beats_teacher_forced_cpu() -> None:
    """`fs-9q0e`: MixQuant/QEP cross-layer drift compensation + float64 Woodbury + zero repack err."""
    rng = np.random.default_rng(909)
    # 1. Verify float64 Woodbury path (N < in_d / 2) produces finite positive-diag Cholesky factor
    x_wide = rng.normal(0.0, 1.0, (64, 256)).astype(np.float32)
    u_wide, dead_wide = compute_gptq_cholesky_hinv(x_wide, damp_ratio=0.01, drq_beta=0.0)
    assert np.all(np.isfinite(u_wide))
    assert float(np.min(np.diag(u_wide))) > 1e-6
    assert not bool(dead_wide.any())

    # 2. Verify QEP target reduces quantized-upstream output error vs uncompensated W0
    n_tok, d = 128, 128
    x_fp = rng.normal(0.0, 1.0, (n_tok, d)).astype(np.float32)
    # Correlated upstream drift (scaling + directional bias from prior 3-bit layer)
    drift = 0.25 * x_fp + rng.normal(0.0, 0.05, (n_tok, d)).astype(np.float32)
    x_hat = x_fp + drift
    w0 = rng.normal(0.0, 0.08, (64, d)).astype(np.float32)

    w_opt, info = compute_mixquant_qep_target(w0, x_hat, x_fp, alpha=0.5, qep_damp_ratio=0.05)
    assert info["qep_applied"] == 1.0
    assert info["rel_weight_shift"] > 0.0
    y_fp = x_fp @ w0.T
    err_uncomp = float(np.mean((x_hat @ w0.T - y_fp) ** 2))
    err_qep = float(np.mean((x_hat @ w_opt.T - y_fp) ** 2))
    assert err_qep < err_uncomp * 0.5

    # 3. Verify quantize_model_gptq_sequential end-to-end on a 3-layer stack (3-bit + 4-bit mixed)
    weights = [rng.normal(0.0, 0.12, (128, 128)).astype(np.float32) for _ in range(3)]
    x0 = rng.normal(0.0, 1.0, (128, 128)).astype(np.float32)

    # Teacher-forced baseline
    h_fp = x0
    tf_mods = []
    for i, w in enumerate(weights):
        bits_i = 3 if i < 2 else 4
        ql, st = quantize_gptq_linear(w, h_fp, bits=bits_i, group_size=64, act_dtype=mx.bfloat16)
        assert st["repack_max_err"] == 0.0
        tf_mods.append(ql)
        h_fp = np.tanh(h_fp @ w.T).astype(np.float32)

    def _run_stack(mods: list) -> np.ndarray:
        h = mx.array(x0, dtype=mx.bfloat16)
        for mod in mods:
            h = mx.tanh(mod(h))
        mx.eval(h)
        return np.asarray(h.astype(mx.float32))

    y_tf_final = _run_stack(tf_mods)
    mse_tf = float(np.mean((y_tf_final - h_fp) ** 2))

    # Sequential MixQuant-QEP propagation
    seq_mods: list = []

    def _run_fp(i: int, st_fp: np.ndarray):
        return np.tanh(st_fp @ weights[i].T).astype(np.float32), {"proj": st_fp}

    def _q_adv(i: int, st_hat: np.ndarray, cap_fp, q_fn):
        pname = f"layers.{i}.proj"
        ql, stats = q_fn(pname, weights[i], st_hat, cap_fp["proj"])
        seq_mods.append(ql)
        h_next = mx.tanh(ql(mx.array(st_hat, dtype=mx.bfloat16)))
        mx.eval(h_next)
        return np.asarray(h_next.astype(mx.float32)), {pname: stats}

    summary = quantize_model_gptq_sequential(
        [{"idx": i} for i in range(3)],
        init_state=x0,
        run_layer_fp=_run_fp,
        quantize_and_advance_layer=_q_adv,
        bits_by_name={"layers.0.proj": 3, "layers.1.proj": 3, "layers.2.proj": 4},
        group_size=64,
        qep_alpha=0.5,
        qep_damp_ratio=0.05,
    )
    assert summary["num_layers"] == 3
    assert summary["num_projections"] == 3
    assert summary["max_repack_err"] == 0.0
    assert summary["projections"]["layers.2.proj"]["bits"] == 4
    y_seq_final = _run_stack(seq_mods)
    mse_seq = float(np.mean((y_seq_final - h_fp) ** 2))
    assert mse_seq < mse_tf
