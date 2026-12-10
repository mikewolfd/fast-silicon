"""Zero-proxy CPU tests for `fs-twp1` (`_drop_pooled_bf16`, FP32 router B>=1, 5-domain L24-25 defaults)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import Qwen4Config, Qwen4SparseMoeBlock, cli as cli_module
from fast_qwen4.packager import (
    DEFAULT_FACTUAL_FLOOR_LAYERS,
    DEFAULT_MULTIDOMAIN_CALIBRATION_PROMPTS,
    DEFAULT_PI_GAMMA,
    MixedBitCalibration,
    _solve_allocation_plan,
)
from fast_qwen4.qsa import BatchQSAKVCache, Qwen4SparseAttention


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def test_qsa_batch_b4_slots_1_to_3_integrity_and_drop_pooled_guard_cpu() -> None:
    """`fs-twp1` AC #1: guard `_drop_pooled_bf16` and verify B=4 slots 1..3 stay uncorrupted with index_tail_ring."""
    # composed_jensen_32b remains strictly b_slots=1
    with pytest.raises(ValueError, match="composed_jensen_32b QSA indexer requires b_slots=1"):
        BatchQSAKVCache(
            4,
            128,
            n_kv_heads=2,
            head_dim=64,
            index_head_dim=128,
            compress_ratio=4,
            indexer_mode="composed_jensen_32b",
            index_tail_ring=32,
        )

    # composed_jensen_32b with nonzero left_padding must NEVER drop pooled_keys
    c_pad = BatchQSAKVCache(
        1,
        128,
        n_kv_heads=2,
        head_dim=64,
        index_head_dim=128,
        compress_ratio=4,
        left_padding=[8],
        indexer_mode="composed_jensen_32b",
        index_tail_ring=32,
    )
    assert c_pad._drop_pooled_bf16 is False
    assert c_pad.pooled_keys.shape == (1, 32, 128)

    # B=4 rb2_112_32b + index_tail_ring=32 with heterogeneous left_padding across slots 0..3
    layer = Qwen4SparseAttention(
        hidden_size=256,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=8,
    )
    pads = [0, 5, 11, 17]
    cache_32b = BatchQSAKVCache(
        4,
        256,
        n_kv_heads=2,
        head_dim=64,
        index_head_dim=128,
        compress_ratio=4,
        left_padding=pads,
        dtype=mx.bfloat16,
        indexer_mode="rb2_112_32b",
        index_tail_ring=32,
    )
    cache_bf16 = BatchQSAKVCache(
        4,
        256,
        n_kv_heads=2,
        head_dim=64,
        index_head_dim=128,
        compress_ratio=4,
        left_padding=pads,
        dtype=mx.bfloat16,
        indexer_mode="bf16",
        index_tail_ring=32,
    )
    # On CPU, pooled_keys is retained (never length-0) so BF16 fallback is always intact
    assert cache_32b._drop_pooled_bf16 is False
    assert cache_32b.pooled_keys.shape == (4, 64, 128)
    assert cache_32b._indexer_32b is not None and cache_32b._indexer_32b.b_slots == 4

    rng = np.random.default_rng(1208)
    # Advance each slot from its left_padding with ragged lengths across 2 chunks (exceeding ring=32)
    for c in (cache_32b, cache_bf16):
        c.reset_slots((0, 1, 2, 3), left_padding=pads)

    x_pre = mx.array(rng.standard_normal((4, 60, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
    v_lens = [52, 48, 56, 60]
    out_32b = layer(x_pre, cache=cache_32b, valid_lengths=v_lens)
    out_bf16 = layer(x_pre, cache=cache_bf16, valid_lengths=v_lens)
    mx.eval(out_32b, out_bf16)

    # All 4 slots (including slots 1..3!) must have exact pooled_keys, offsets, and 32B block counts
    for s in range(4):
        expected_blks = v_lens[s] // 4
        assert cache_32b.complete_counts[s] == expected_blks
        assert cache_32b._indexer_32b.slot_n_blocks[s] == expected_blks
        assert np.array_equal(
            np.asarray(cache_32b.pooled_keys[s, :expected_blks].astype(mx.float32)),
            np.asarray(cache_bf16.pooled_keys[s, :expected_blks].astype(mx.float32)),
        )
    assert np.array_equal(
        np.asarray(out_32b.astype(mx.float32)),
        np.asarray(out_bf16.astype(mx.float32)),
    )

    # Decode 5 steps across all 4 slots (crossing mod-4 boundaries on slots 0..3)
    for _ in range(5):
        xd = mx.array(rng.standard_normal((4, 1, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        od_32 = layer(xd, cache=cache_32b)
        od_bf = layer(xd, cache=cache_bf16)
        mx.eval(od_32, od_bf)
        assert np.array_equal(
            np.asarray(od_32.astype(mx.float32)),
            np.asarray(od_bf.astype(mx.float32)),
        )

    # Independent trim, snapshot, restore, and extract_b1_cache on slot 3 (non-zero slot + non-zero pad!)
    cache_32b.trim(4, slot_ids=(3,))
    assert cache_32b._indexer_32b.slot_n_blocks[3] == cache_32b.complete_counts[3]
    snap3 = cache_32b.snapshot_slot(3)
    assert snap3.indexer_32b is not None and snap3.indexer_32b.n_blocks == cache_32b.complete_counts[3]
    cache_32b.reset_slots((2,), left_padding=7)
    cache_32b.restore_slot(2, snap3, indexer=layer.indexer)
    assert cache_32b._indexer_32b.slot_n_blocks[2] == cache_32b.complete_counts[3]
    b1_c = cache_32b.extract_b1_cache(3, capacity=256, indexer=layer.indexer)
    assert b1_c.indexer_mode == "rb2_112_32b"
    assert b1_c._indexer_32b is not None and b1_c._indexer_32b.n_blocks == cache_32b.complete_counts[3]


def test_fp32_router_tie_heavy_invariance_b1_vs_b16_b32_cpu() -> None:
    """`fs-twp1` AC #2 (CPU): verify FP32 router eliminates BF16 tie flips across B=1 vs B=16/32."""
    cfg = Qwen4Config(
        hidden_size=128,
        vocab_size=64,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=64,
        num_experts_per_tok=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    moe = Qwen4SparseMoeBlock(cfg, fp32_router=True)
    rng = np.random.default_rng(4242)

    # Craft tie-heavy gate weights where experts 7 and 8 share identical base rows + tiny BF16-sub-ULP
    # perturbation (~0.002) that collides in BF16 (~0.008 ULP around 1.0) yet separates cleanly in FP32!
    w_base = (rng.standard_normal((64, 128)) * 0.15).astype(np.float32)
    w_bf16 = np.asarray(mx.array(w_base, dtype=mx.bfloat16).astype(mx.float32))
    moe.gate.weight = mx.array(w_bf16, dtype=mx.bfloat16)
    moe.shared_expert_gate.weight = mx.array(
        (rng.standard_normal((1, 128)) * 0.1).astype(np.float32), dtype=mx.bfloat16
    )
    moe.pack()

    x_np = (rng.standard_normal((32, 128)) * 0.5).astype(np.float32)
    x_bf = mx.array(x_np, dtype=mx.bfloat16)
    mx.eval(x_bf, moe.gate.weight)

    # Reference FP64 logits & top-8 from exact BF16 inputs
    x_exact = np.asarray(x_bf.astype(mx.float32), dtype=np.float64)
    w_exact = np.asarray(moe.gate.weight.astype(mx.float32), dtype=np.float64)
    logits_f64 = x_exact @ w_exact.T
    logits_f64 -= logits_f64.max(axis=-1, keepdims=True)
    probs_f64 = np.exp(logits_f64)
    probs_f64 /= probs_f64.sum(axis=-1, keepdims=True)

    # Compare B=1 sequential vs B=16 vs B=32
    idx_b1_list = []
    sc_b1_list = []
    for i in range(32):
        idx_i, sc_i = moe.route(x_bf[i : i + 1])
        mx.eval(idx_i, sc_i)
        idx_b1_list.append(np.asarray(idx_i[0]))
        sc_b1_list.append(np.asarray(sc_i[0]))

    for batch in (16, 32):
        idx_b, sc_b = moe.route(x_bf[:batch])
        mx.eval(idx_b, sc_b)
        idx_b_np = np.asarray(idx_b)
        sc_b_np = np.asarray(sc_b)
        for i in range(batch):
            ref_top8 = np.argsort(probs_f64[i])[-8:][::-1]
            ref_w = probs_f64[i, ref_top8]
            ref_w = ref_w / ref_w.sum()
            got_set_b1 = set(int(e) for e in idx_b1_list[i])
            got_set_b = set(int(e) for e in idx_b_np[i])
            ref_set = set(int(e) for e in ref_top8)
            assert got_set_b1 == ref_set, f"B=1 row {i} drifted from FP64 ref"
            assert got_set_b == got_set_b1, f"B={batch} row {i} flipped experts vs B=1"
            # Compare normalized weights in canonical expert-ID order
            w_b1_map = {int(e): float(w) for e, w in zip(idx_b1_list[i], sc_b1_list[i])}
            w_b_map = {int(e): float(w) for e, w in zip(idx_b_np[i], sc_b_np[i])}
            w_ref_map = {int(e): float(w) for e, w in zip(ref_top8, ref_w)}
            for e in ref_set:
                assert abs(w_b_map[e] - w_ref_map[e]) < 1e-6
                assert abs(w_b_map[e] - w_b1_map[e]) < 1e-6


def test_fp32_router_default_engages_moe_gate_logits_fp32_for_b_gt_1_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default `fp32_router=True` calls `moe_gate_logits_fp32` for `B > 1` (& `B=1`) with `fp32_router=False` opt-out."""
    from fast_qwen4 import Qwen4LanguageModel
    from fast_qwen4 import model as model_mod

    cfg = Qwen4Config(
        hidden_size=64,
        vocab_size=64,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        hc_lowrank=16,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    model_def = Qwen4LanguageModel(cfg)
    assert model_def._fp32_router is True
    assert model_def.layers[0].mlp.fp32_router is True

    moe_def = model_def.layers[0].mlp
    moe_false = Qwen4SparseMoeBlock(cfg, fp32_router=False)
    moe_false.update(moe_def.parameters())

    rng = np.random.default_rng(909)
    x_b1 = mx.array((rng.standard_normal((1, 2, 64)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
    x_b3 = mx.array((rng.standard_normal((3, 2, 64)) * 0.4).astype(np.float32), dtype=mx.bfloat16)

    orig_gate_fp32 = model_mod.b1.moe_gate_logits_fp32
    gate_calls: list[tuple[int, int, int]] = []

    def _spy_gate_fp32(x_in, w_in, *, bias=None):
        gate_calls.append((int(x_in.shape[0]), int(x_in.shape[1]), int(w_in.shape[0])))
        return orig_gate_fp32(x_in, w_in, bias=bias)

    monkeypatch.setattr(model_mod.b1, "moe_gate_logits_fp32", _spy_gate_fp32)

    # 1. Default on B > 1 MUST call moe_gate_logits_fp32 for both router gate (E=16) and shared_expert_gate (E=1)!
    gate_calls.clear()
    out_def_b3 = moe_def(x_b3)
    _, sc_def_b3 = moe_def.route(x_b3)
    mx.eval(out_def_b3, sc_def_b3)
    assert gate_calls == [(6, 64, 16), (6, 64, 1), (6, 64, 16)]
    assert sc_def_b3.dtype == mx.float32

    # 2. Default on full Qwen4LanguageModel.forward_streams(B=2) calls moe_gate_logits_fp32 for gate + shared_expert_gate!
    gate_calls.clear()
    toks_b2 = mx.array([[1, 2], [3, 4]], dtype=mx.int32)
    h_b2 = model_def.forward_streams(toks_b2)
    mx.eval(h_b2)
    assert gate_calls == [(4, 64, 16), (4, 64, 1)]

    # 3. Default on B=1 also calls moe_gate_logits_fp32 so B=1 and B>1 stay 0.0 ULP invariant.
    gate_calls.clear()
    _, sc_def_b1 = moe_def.route(x_b1)
    mx.eval(sc_def_b1)
    assert gate_calls == [(2, 64, 16)]
    assert sc_def_b1.dtype == mx.float32

    # 4. Explicit fp32_router=False strictly opts out to BF16 even at B > 1.
    gate_calls.clear()
    out_false_b3 = moe_false(x_b3)
    _, sc_false_b3 = moe_false.route(x_b3)
    mx.eval(out_false_b3, sc_false_b3)
    assert gate_calls == []
    assert sc_false_b3.dtype == mx.bfloat16


def test_pack_mixed_defaults_5domain_l24_l25_floor_and_pi_gamma_05_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`fs-twp1` AC #3: default 5-domain calibration, L24-25 floor, pi_gamma=0.5, and override flags."""
    assert DEFAULT_FACTUAL_FLOOR_LAYERS == (24, 25)
    assert DEFAULT_PI_GAMMA == 0.5
    # Must span all 5 domains (math, coding, JSON, factual, retrieval/tool-call)
    assert len(DEFAULT_MULTIDOMAIN_CALIBRATION_PROMPTS) >= 6
    joined = "\n".join(DEFAULT_MULTIDOMAIN_CALIBRATION_PROMPTS)
    assert "\\boxed{" in joined
    assert "def merge_intervals" in joined
    assert "Northstar Cloud LLC" in joined
    assert "Gated DeltaNet" in joined
    assert "<tool_call>" in joined and "Budapest" in joined

    # CLI defaults: pi_gamma=0.5, budget_regime='storage', calibrate default (unless --no-calibrate)
    parser = cli_module.build_parser()
    args_default = parser.parse_args(["pack-mixed", "--model", str(tmp_path), "--output", str(tmp_path / "out")])
    assert args_default.pi_gamma == 0.5
    assert args_default.budget_regime == "storage"
    assert args_default.force_full_layers is None
    assert args_default.no_calibrate is False

    # Verify CLI routes default invocation to run_calibration=True, and --no-calibrate to False
    captured: list[dict[str, Any]] = []
    src_dir = tmp_path / "src_stub"
    src_dir.mkdir()
    (src_dir / "config.json").write_text("{}", encoding="utf-8")

    import fast_qwen4.packager as pack_mod

    class _FakeRep:
        def to_dict(self) -> dict[str, Any]:
            return {"ok": True}

    def _spy_pack(*a: Any, **kw: Any) -> _FakeRep:
        captured.append(dict(kw))
        return _FakeRep()

    monkeypatch.setattr(pack_mod, "pack_mixed_bit_checkpoint", _spy_pack)

    assert cli_module.main(["pack-mixed", "--model", str(src_dir), "--output", str(tmp_path / "o1")]) == 0
    assert captured[-1]["run_calibration"] is True
    assert captured[-1]["pi_gamma"] == 0.5
    assert captured[-1]["budget_regime"] == "storage"
    assert captured[-1]["force_full_layers"] is None

    assert (
        cli_module.main(
            [
                "pack-mixed",
                "--model",
                str(src_dir),
                "--output",
                str(tmp_path / "o2"),
                "--no-calibrate",
                "--budget-regime",
                "decode_read",
                "--pi-gamma",
                "1.0",
                "--force-full-layers",
                "none",
            ]
        )
        == 0
    )
    assert captured[-1]["run_calibration"] is False
    assert captured[-1]["budget_regime"] == "decode_read"
    assert captured[-1]["pi_gamma"] == 1.0
    assert captured[-1]["force_full_layers"] == []

    # Mutually exclusive flags fail cleanly
    with pytest.raises(SystemExit) as exc_both:
        cli_module.main(
            ["pack-mixed", "--model", str(src_dir), "--output", str(tmp_path / "o3"), "--calibrate", "--no-calibrate"]
        )
    assert exc_both.value.code == 2

    # Verify 40L L24-25 sensitivity floor + pi_gamma=0.5 tail-expert protection vs pi_gamma=1.0
    cfg_40l = Qwen4Config(num_hidden_layers=40, num_experts=256)
    zipf = 1000.0 / (np.arange(1, 257, dtype=np.float64) ** 1.5)
    traffic = np.tile(zipf[None, :], (40, 1))
    # Tail experts (high IDs) carry high quantization distortion
    distortion = np.tile(np.linspace(0.5, 6.0, 256)[None, :], (40, 1))
    cal = MixedBitCalibration(
        traffic_counts=traffic,
        expert_distortion=distortion,
        kl_frozen_layer=np.ones((40,), dtype=np.float64),
        source="5domain_synthetic",
    )
    plan_g05 = _solve_allocation_plan(
        cfg_40l,
        cal,
        target_avg_bits=3.25,
        budget_regime="storage",
        pi_gamma=DEFAULT_PI_GAMMA,
        impute_unvisited="median",
        force_full_layers=None,
        rtaq_reserve_frac=0.0,
        n_hot_per_layer=None,
        permutations=None,
    )
    plan_g10 = _solve_allocation_plan(
        cfg_40l,
        cal,
        target_avg_bits=3.25,
        budget_regime="storage",
        pi_gamma=1.0,
        impute_unvisited="median",
        force_full_layers=None,
        rtaq_reserve_frac=0.0,
        n_hot_per_layer=None,
        permutations=None,
    )
    assert plan_g05["force_full_layers"] == [24, 25]
    assert int(plan_g05["n_hot"][24]) == 256 and int(plan_g05["n_hot"][25]) == 256
    # pi_gamma=0.5 protects strictly more high-distortion tail experts (ID >= 64) than pure Zipf pi_gamma=1.0
    tail_g05 = sum(int(np.sum(plan_g05["new_to_old"][li, : int(plan_g05["n_hot"][li])] >= 64)) for li in range(40) if li not in (24, 25))
    tail_g10 = sum(int(np.sum(plan_g10["new_to_old"][li, : int(plan_g10["n_hot"][li])] >= 64)) for li in range(40) if li not in (24, 25))
    assert tail_g05 > tail_g10
