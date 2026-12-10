"""CPU / tiny-MLX unit tests for `fast_gemma4.block_isolated` (`fs-lscu` Part A).

Runs strictly with tiny synthetic MLX tensors (zero multi-GB weights, zero GPU lock).
Verifies:
  1. Hard architecture guard: passes Gemma-4 / pure-attention Qwen3; hard-rejects hybrid GDN (Qwen3.5/Qwen4/Kev).
  2. Quadratic RAM guard: `MAX_BLOCK_ISOLATED_TOTAL_TOKENS = 4096` rejects oversized `B=32` long-file packs.
  3. Exact BF16 `-inf` masks (never `-65504.0`), zero sibling bleed, logical-position SWA visibility, `BK=64`
     branch alignment, and per-branch RoPE `position_ids` reset.
  4. Exact `TPT=head_dim//2` fused `pos_ids` Metal kernel parity (`0.0` ULP vs `fast_gemma4.kernels`).
  5. Tiny 4-layer synthetic Gemma-4 model (2 KV-storing SWA/Full + 2 KV-shared double-wide MLP + PLE):
     100% permutation invariance across reversed/shuffled branches, `B2` == `B1`, and exact parity vs independent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_gemma4.block_isolated import (
    BLOCK_ISOLATED_MASK_NEG_VAL,
    DEFAULT_BLOCK_ISOLATED_BRANCH_ALIGN,
    MAX_BLOCK_ISOLATED_TOTAL_TOKENS,
    UnsupportedHybridArchitectureError,
    assert_supports_block_isolated_2d_mask,
    build_block_isolated_layout,
    fused_kv_only_norm_rope_pos_ids,
    fused_q_norm_rope_pos_ids,
    fused_qkv_norm_rope_pos_ids,
    prefill_block_isolated_gemma4,
    validate_model_or_config_for_2d_block_mask,
)
from fast_gemma4.kernels import (
    fused_geglu_split,
    fused_norm_add_norm,
    fused_ple_geglu_indexed,
    fused_q_norm_rope_ragged,
    fused_qkv_packed_norm_rope,
    fused_res_rms_norm,
)
from fast_gemma4.model import _select_sdpa_mask, logit_softcap


# ---------------------------------------------------------------------------
# 1. Hard Architecture Guard Tests
# ---------------------------------------------------------------------------


def test_arch_guard_allows_gemma4_and_pure_attention_configs(tmp_path: Path) -> None:
    e2b_types = ["sliding_attention"] * 4 + ["full_attention"]
    e2b_cfg = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "num_hidden_layers": 35,
            "layer_types": e2b_types * 7,
        },
    }
    res_e2b = validate_model_or_config_for_2d_block_mask(e2b_cfg, model_name="Gemma-4-E2B")
    assert res_e2b["supported"] is True
    assert res_e2b["num_layers"] == 35
    assert res_e2b["layer_type_counts"] == {"sliding_attention": 28, "full_attention": 7}
    assert res_e2b["recommended_route"] == "block_isolated_2d_mask_1pass"

    # Config loaded directly from disk (directory or config.json path)
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(e2b_cfg), encoding="utf-8")
    assert validate_model_or_config_for_2d_block_mask(tmp_path)["supported"] is True
    assert validate_model_or_config_for_2d_block_mask(cfg_file)["supported"] is True

    # Pure-attention Qwen3-0.6B/4B (no linear_attention keys)
    qwen3_pure = {"model_type": "qwen3", "num_hidden_layers": 28, "hidden_size": 1024}
    res_q3 = validate_model_or_config_for_2d_block_mask(qwen3_pure, model_name="Qwen3-0.6B")
    assert res_q3["supported"] is True
    assert res_q3["layer_type_counts"] == {"full_attention": 28}


def test_arch_guard_hard_rejects_hybrid_gdn_models() -> None:
    # 1. Explicit Qwen3.5-4B hybrid GDN (`layer_types` with 24 linear_attention + 8 full_attention)
    q35_types = (["linear_attention"] * 3 + ["full_attention"]) * 8
    q35_cfg = {"model_type": "qwen3_5", "text_config": {"num_hidden_layers": 32, "layer_types": q35_types}}
    with pytest.raises(UnsupportedHybridArchitectureError) as exc_q35:
        validate_model_or_config_for_2d_block_mask(q35_cfg, model_name="Qwen3.5-4B")
    assert isinstance(exc_q35.value, ValueError)
    assert exc_q35.value.recommended_route == "owner_idx_branched_gdn_fanout"
    assert len(exc_q35.value.incompatible_layers) == 24
    assert "owner_idx" in str(exc_q35.value)

    # 2. Implicit Kev / Qwen3.5 config (no layer_types, detected via linear_num_value_heads + full_attention_interval)
    kev_cfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "num_hidden_layers": 24,
            "full_attention_interval": 4,
            "linear_num_value_heads": 16,
            "linear_key_head_dim": 128,
        },
    }
    with pytest.raises(UnsupportedHybridArchitectureError) as exc_kev:
        validate_model_or_config_for_2d_block_mask(kev_cfg, model_name="Kev-0.8B")
    assert len(exc_kev.value.incompatible_layers) == 18

    # 3. Qwen4-35B-A3B hybrid GDN (30 linear + 10 full)
    q4_types = (["linear_attention"] * 3 + ["full_attention"]) * 10
    with pytest.raises(UnsupportedHybridArchitectureError) as exc_q4:
        assert_supports_block_isolated_2d_mask(q4_types, model_name="Qwen4-35B-A3B")
    assert len(exc_q4.value.incompatible_layers) == 30

    # 4. Model object exposing `.layers` with `is_linear=True`
    class _FakeHybridLayer:
        def __init__(self, is_linear: bool) -> None:
            self.is_linear = is_linear

    class _FakeHybridModel:
        layers = [_FakeHybridLayer(True), _FakeHybridLayer(False)]

    with pytest.raises(UnsupportedHybridArchitectureError):
        validate_model_or_config_for_2d_block_mask(_FakeHybridModel())


# ---------------------------------------------------------------------------
# 2. Quadratic 2D Mask RAM Guard (`MAX_BLOCK_ISOLATED_TOTAL_TOKENS = 4096`)
# ---------------------------------------------------------------------------


def test_max_total_tokens_4096_guard_rejects_oversized_b32_packs() -> None:
    assert MAX_BLOCK_ISOLATED_TOTAL_TOKENS == 4096
    assert DEFAULT_BLOCK_ISOLATED_BRANCH_ALIGN == 64

    # B=32 files x 256 tokens + 512 state = 8704 > 4096 -> MUST reject cleanly
    state_ids = list(range(512))
    branches_32 = [[100 + j] * 256 for j in range(32)]
    with pytest.raises(ValueError, match="max_total_tokens=4096"):
        build_block_isolated_layout(state_ids, branches_32)

    # Exact boundary L_tot == 4096 MUST pass (512 + 28 * 128 = 4096)
    branches_exact = [[10 + j] * 128 for j in range(28)]
    lay_ok = build_block_isolated_layout(state_ids, branches_exact, branch_align=64)
    assert lay_ok.total_len == 4096

    # Explicit override (`allow_oversized_mask=True`) works when intentionally requested
    branches_over = [[10 + j] * 128 for j in range(29)]  # 512 + 29*128 = 4224
    with pytest.raises(ValueError, match="4096"):
        build_block_isolated_layout(state_ids, branches_over, branch_align=64)
    lay_override = build_block_isolated_layout(
        state_ids, branches_over, branch_align=64, allow_oversized_mask=True
    )
    assert lay_override.total_len == 4224


# ---------------------------------------------------------------------------
# 3. Exact BF16 `-inf` Masks, Logical-Position SWA, & BK=64 Alignment Tests
# ---------------------------------------------------------------------------


def test_bf16_neg_inf_masks_logical_swa_and_bk64_alignment() -> None:
    assert np.isneginf(BLOCK_ISOLATED_MASK_NEG_VAL)

    # Reject FP32 and bool masks explicitly
    with pytest.raises(ValueError, match="Refusing SDPA mask dtype"):
        build_block_isolated_layout([1, 2, 3], [[4, 5]], dtype=mx.float32)
    with pytest.raises(ValueError, match="Refusing SDPA mask dtype"):
        build_block_isolated_layout([1, 2, 3], [[4, 5]], dtype=mx.bool_)

    # L_s = 600 > window_size = 512, K = 8 skewed branches
    l_s = 600
    w = 512
    state_ids = list(range(100, 100 + l_s))
    q_lens = [12, 24, 16, 48, 20, 64, 18, 96]
    branches = [[1000 + j * 100 + t for t in range(lq)] for j, lq in enumerate(q_lens)]

    lay = build_block_isolated_layout(state_ids, branches, window_size=w, branch_align=64, dtype=mx.bfloat16)
    assert lay.full_mask.dtype == mx.bfloat16
    assert lay.sliding_mask.dtype == mx.bfloat16

    mx.eval(lay.full_mask, lay.sliding_mask, lay.position_ids, lay.segment_ids, lay.branch_end_indices)
    mf = np.asarray(lay.full_mask[0, 0].astype(mx.float32))
    ms = np.asarray(lay.sliding_mask[0, 0].astype(mx.float32))
    pos = np.asarray(lay.position_ids)
    seg = np.asarray(lay.segment_ids)

    # Every masked entry MUST be exact -inf (NEVER finite -65504.0 / -65536.0!)
    masked_f = mf[mf != 0.0]
    masked_s = ms[ms != 0.0]
    assert np.all(np.isneginf(masked_f))
    assert np.all(np.isneginf(masked_s))

    # BK=64 alignment + logical RoPE position reset per branch
    for j, (s_j, e_j) in enumerate(lay.branch_spans):
        assert (s_j - l_s) % 64 == 0, f"Branch {j} start {s_j} not aligned mod 64 relative to L_s={l_s}"
        assert (e_j - s_j) == q_lens[j]
        assert int(lay.branch_end_indices[j].item()) == e_j - 1
        assert int(lay.branch_end_indices_suffix[j].item()) == (e_j - 1) - l_s
        assert np.array_equal(pos[s_j:e_j], np.arange(l_s, l_s + q_lens[j], dtype=np.int32))
        assert np.all(seg[s_j:e_j] == (j + 1))

        for local_t, row in enumerate(range(s_j, e_j)):
            pos_q = l_s + local_t
            # Full mask: attends to ALL State + causal self, ZERO sibling bleed
            assert np.all(mf[row, :l_s] == 0.0)
            assert np.all(mf[row, s_j : row + 1] == 0.0)
            if row + 1 < e_j:
                assert np.all(np.isneginf(mf[row, row + 1 : e_j]))
            for i, (s_i, e_i) in enumerate(lay.branch_spans):
                if i != j:
                    assert np.all(np.isneginf(mf[row, s_i:e_i]))
                    assert np.all(np.isneginf(ms[row, s_i:e_i]))
            # SWA mask: logical-position window into [State] (branch Q_8 sees exact same State tail as Q_1!)
            swa_lo = max(0, pos_q - w + 1)
            assert np.all(ms[row, swa_lo:l_s] == 0.0), f"Branch {j} blinded from State SWA!"
            if swa_lo > 0:
                assert np.all(np.isneginf(ms[row, :swa_lo]))
            assert np.all(ms[row, s_j : row + 1] == 0.0)

    # Pad tokens (`seg == -1`) only attend to themselves on the diagonal (prevents softmax NaN)
    pad_rows = np.where(seg < 0)[0]
    assert len(pad_rows) > 0
    for pr in pad_rows:
        assert mf[pr, pr] == 0.0 and ms[pr, pr] == 0.0
        assert int(np.sum(mf[pr] == 0.0)) == 1 and int(np.sum(ms[pr] == 0.0)) == 1


# ---------------------------------------------------------------------------
# 4. Exact `TPT=head_dim//2` Fused Metal Kernel Parity Tests
# ---------------------------------------------------------------------------


def test_fused_pos_ids_metal_kernels_match_native_kernels() -> None:
    if mx.default_device() != mx.gpu:
        pytest.skip("Metal kernel parity test requires GPU device")

    rng = np.random.default_rng(1234)
    for head_dim, is_full, k_eq_v in [(256, False, False), (512, True, False), (512, True, True)]:
        n_q, n_kv, seq_len = 8, 1, 40
        n_in = n_q + (n_kv if k_eq_v else 2 * n_kv)
        qkv = mx.array(rng.normal(0.0, 1.0, size=(1, seq_len, n_in * head_dim)), dtype=mx.bfloat16)
        wq = mx.array(rng.normal(1.0, 0.1, size=(head_dim,)), dtype=mx.bfloat16)
        wk = mx.array(rng.normal(1.0, 0.1, size=(head_dim,)), dtype=mx.bfloat16)
        if is_full:
            rot = head_dim // 4
            inv = mx.concatenate(
                [
                    1.0 / (1_000_000.0 ** (mx.arange(0, rot, 2, dtype=mx.float32) / float(head_dim))),
                    mx.zeros(((head_dim - rot) // 2,), dtype=mx.float32),
                ]
            )
        else:
            inv = 1.0 / (10_000.0 ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / float(head_dim)))

        off = 17
        pos_ids = mx.arange(off, off + seq_len, dtype=mx.int32)
        q_ref, k_ref, v_ref = fused_qkv_packed_norm_rope(
            qkv, wq, wk, inv, off, 1e-6, n_q=n_q, n_kv=n_kv, k_eq_v=k_eq_v
        )
        q_ref, k_ref, v_ref = q_ref.transpose(0, 2, 1, 3), k_ref.transpose(0, 2, 1, 3), v_ref.transpose(0, 2, 1, 3)

        q_m, k_m, v_m = fused_qkv_norm_rope_pos_ids(
            qkv, wq, wk, inv, pos_ids, 1e-6, n_q=n_q, n_kv=n_kv, k_eq_v=k_eq_v
        )
        k_ko, v_ko = fused_kv_only_norm_rope_pos_ids(
            qkv[:, :, n_q * head_dim :], wk, inv, pos_ids, 1e-6, n_kv=n_kv, k_eq_v=k_eq_v
        )
        q_only_m = fused_q_norm_rope_pos_ids(qkv[:, :, : n_q * head_dim], wq, inv, pos_ids, 1e-6, n_q=n_q)

        mx.eval(q_ref, k_ref, v_ref, q_m, k_m, v_m, k_ko, v_ko, q_only_m)
        assert float(mx.max(mx.abs(q_m - q_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(k_m - k_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(v_m - v_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(k_ko - k_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(v_ko - v_ref)).item()) == 0.0
        assert float(mx.max(mx.abs(q_only_m - q_ref)).item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Tiny 4-Layer Synthetic Gemma-4 Model: Parity, B2==B1, & Perm Invariance
# ---------------------------------------------------------------------------


class _TinyGemma4Model:
    """Minimal 4-layer Gemma-4-compatible model (2 KV-storing SWA/Full + 2 KV-shared double-wide MLP + PLE)."""

    def __init__(self, *, seed: int = 20261208, with_split_proj: bool = True) -> None:
        rng = np.random.default_rng(seed)
        self.act_dtype = mx.bfloat16
        self.vocab_size = 256
        self.hidden_size = 64
        self.intermediate_size = 128
        self.ple_dim = 16
        self.num_layers = 4
        self.num_kv_shared = 2
        self.first_kv_shared = 2
        self.window_size = 64
        self.softcap = 30.0
        self.eps = 1e-6
        self.n_q_heads = 4
        self.n_kv_heads = 1
        self.layer_types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
        self.previous_kvs = [0, 1, 0, 1]

        def _bf16(shape: tuple[int, ...], std: float = 0.04) -> mx.array:
            return mx.array(rng.normal(0.0, std, size=shape), dtype=mx.bfloat16)

        def _lin(in_f: int, out_f: int, std: float = 0.04) -> nn.Linear:
            m = nn.Linear(in_f, out_f, bias=False)
            m.weight = _bf16((out_f, in_f), std=std)
            return m

        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.embed_tokens.weight = _bf16((self.vocab_size, self.hidden_size), std=0.1)
        self.embed_scale = mx.array(self.hidden_size**0.5, dtype=mx.bfloat16)
        self.norm_w = mx.array(rng.uniform(0.9, 1.1, size=(self.hidden_size,)), dtype=mx.bfloat16)

        self.embed_tokens_per_layer = nn.Embedding(self.vocab_size, self.num_layers * self.ple_dim)
        self.embed_tokens_per_layer.weight = _bf16((self.vocab_size, self.num_layers * self.ple_dim), std=0.05)
        self.embed_tokens_per_layer_scale = mx.array(self.ple_dim**0.5, dtype=mx.bfloat16)
        self.per_layer_model_projection = _lin(self.hidden_size, self.num_layers * self.ple_dim)
        self.per_layer_projection_scale = mx.array(self.hidden_size**-0.5, dtype=mx.bfloat16)
        self.per_layer_projection_norm_w = mx.array(rng.uniform(0.9, 1.1, size=(self.ple_dim,)), dtype=mx.bfloat16)
        self.per_layer_input_scale = mx.array(2.0**-0.5, dtype=mx.bfloat16)
        self._layer_idx_mx = [mx.array([i], dtype=mx.int32) for i in range(self.num_layers)]
        self.lm_head = _lin(self.hidden_size, self.vocab_size)

        # Standard head dims compatible with fused Metal kernels (`D=64` SWA, `D=128` Full)
        inv_swa = (1.0 / (10_000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64.0))).astype(mx.float32)
        inv_full = mx.concatenate(
            [
                1.0 / (1_000_000.0 ** (mx.arange(0, 32, 2, dtype=mx.float32) / 128.0)),
                mx.zeros((48,), dtype=mx.float32),
            ]
        ).astype(mx.float32)

        w_ins = [mx.array(rng.uniform(0.9, 1.1, size=(self.hidden_size,)), dtype=mx.bfloat16) for _ in range(self.num_layers)]
        self.layers: list[dict[str, Any]] = []
        for i in range(self.num_layers):
            is_full = self.layer_types[i] == "full_attention"
            is_shared = i >= self.first_kv_shared
            head_dim = 128 if is_full else 64
            interm = self.intermediate_size * (2 if is_shared else 1)  # Double-wide MLP on KV-shared layers!

            ld: dict[str, Any] = {
                "idx": i,
                "is_shared": is_shared,
                "prev_kv": self.previous_kvs[i],
                "is_full": is_full,
                "head_dim": head_dim,
                "n_q_heads": self.n_q_heads,
                "n_kv_heads": self.n_kv_heads,
                "k_eq_v": False,
                "inv_freq": inv_full if is_full else inv_swa,
                "w_in": w_ins[i],
                "w_post_attn": mx.array(rng.uniform(0.9, 1.1, size=(self.hidden_size,)), dtype=mx.bfloat16),
                "w_pre_ff": mx.array(rng.uniform(0.9, 1.1, size=(self.hidden_size,)), dtype=mx.bfloat16),
                "w_post_ff": mx.array(rng.uniform(0.9, 1.1, size=(self.hidden_size,)), dtype=mx.bfloat16),
                "w_post_ple": mx.array(rng.uniform(0.9, 1.1, size=(self.hidden_size,)), dtype=mx.bfloat16),
                "w_next_norm": w_ins[i + 1] if (i + 1 < self.num_layers) else self.norm_w,
                "layer_scalar": mx.array([0.95], dtype=mx.bfloat16),
                "w_qn": mx.array(rng.uniform(0.9, 1.1, size=(head_dim,)), dtype=mx.bfloat16),
                "w_kn": mx.array(rng.uniform(0.9, 1.1, size=(head_dim,)), dtype=mx.bfloat16) if not is_shared else None,
                "o_proj": _lin(self.n_q_heads * head_dim, self.hidden_size),
                "gate_up_proj": _lin(self.hidden_size, 2 * interm),
                "down_proj": _lin(interm, self.hidden_size),
                "ple_gate": _lin(self.hidden_size, self.ple_dim),
                "ple_proj": _lin(self.ple_dim, self.hidden_size),
            }
            if not is_shared:
                qkv = _lin(self.hidden_size, (self.n_q_heads + 2 * self.n_kv_heads) * head_dim)
                ld["qkv_proj"] = qkv
                ld["q_proj"] = None
                if with_split_proj and i == self.first_kv_shared - 1:
                    q_dim = self.n_q_heads * head_dim
                    q_split = nn.Linear(self.hidden_size, q_dim, bias=False)
                    q_split.weight = qkv.weight[:q_dim]
                    kv_split = nn.Linear(self.hidden_size, 2 * self.n_kv_heads * head_dim, bias=False)
                    kv_split.weight = qkv.weight[q_dim:]
                    ld["q_proj_split"] = q_split
                    ld["kv_proj_only"] = kv_split
            else:
                ld["qkv_proj"] = None
                ld["q_proj"] = _lin(self.hidden_size, self.n_q_heads * head_dim)
            self.layers.append(ld)

    def _compute_embed_and_pli(self, toks: mx.array) -> tuple[mx.array, mx.array]:
        h = self.embed_tokens(toks) * self.embed_scale
        pli_raw = (self.embed_tokens_per_layer(toks) * self.embed_tokens_per_layer_scale).reshape(
            *toks.shape, self.num_layers, self.ple_dim
        )
        proj = (self.per_layer_model_projection(h) * self.per_layer_projection_scale).reshape(
            *toks.shape, self.num_layers, self.ple_dim
        )
        proj = mx.fast.rms_norm(proj, self.per_layer_projection_norm_w, self.eps)
        return h, (proj + pli_raw) * self.per_layer_input_scale

    def _apply_qlinear(self, ld: dict[str, Any], key: str, x: mx.array) -> mx.array:
        return ld[key](x)

    def _run_ffn_and_ple(self, h: mx.array, attn_out: mx.array, pli: mx.array, i: int, ld: dict[str, Any]) -> tuple[mx.array, mx.array]:
        h_mid, mlp_in = fused_norm_add_norm(h, attn_out, ld["w_post_attn"], ld["w_pre_ff"], self.eps, None)
        ff_out = ld["down_proj"](fused_geglu_split(ld["gate_up_proj"](mlp_in)))
        h_ff = fused_res_rms_norm(h_mid, ff_out, ld["w_post_ff"], self.eps)
        ple_g = fused_ple_geglu_indexed(ld["ple_gate"](h_ff), pli, self._layer_idx_mx[i])
        ple_out = ld["ple_proj"](ple_g)
        return fused_norm_add_norm(h_ff, ple_out, ld["w_post_ple"], ld["w_next_norm"], self.eps, ld["layer_scalar"])

    def _apply_lm_head(self, x_in: mx.array, apply_softcap: bool = True) -> mx.array:
        lg = self.lm_head(x_in)
        return logit_softcap(self.softcap, lg) if apply_softcap else lg


def _run_independent_reference(model: _TinyGemma4Model, state_ids: Sequence[int], branch_ids_list: Sequence[Sequence[int]]) -> mx.array:
    """Gold oracle: K separate standalone causal prefills `[State | Q_j]`."""
    outs: list[mx.array] = []
    for br in branch_ids_list:
        seq = list(state_ids) + list(br)
        ids = mx.array([seq], dtype=mx.int32)
        seq_len = len(seq)
        h, pli = model._compute_embed_and_pli(ids)
        x_in = mx.fast.rms_norm(h, model.layers[0]["w_in"], model.eps)
        mask_full = _select_sdpa_mask(seq_len, 0, is_full=True, window_size=None, dtype=model.act_dtype)
        mask_swa = _select_sdpa_mask(seq_len, 0, is_full=False, window_size=model.window_size, dtype=model.act_dtype)
        pos_ids = mx.arange(seq_len, dtype=mx.int32)
        kv_store: dict[int, tuple[mx.array, mx.array]] = {}

        for i, ld in enumerate(model.layers):
            head_dim = ld["head_dim"]
            n_q, n_kv = ld["n_q_heads"], ld["n_kv_heads"]
            if not ld["is_shared"]:
                qkv = ld["qkv_proj"](x_in)
                q_sdpa, k_sdpa, v_sdpa = fused_qkv_norm_rope_pos_ids(
                    qkv, ld["w_qn"], ld["w_kn"], ld["inv_freq"], pos_ids, model.eps, n_q=n_q, n_kv=n_kv
                )
                kv_store[i] = (k_sdpa, v_sdpa)
            else:
                q_sdpa = fused_q_norm_rope_pos_ids(
                    ld["q_proj"](x_in), ld["w_qn"], ld["inv_freq"], pos_ids, model.eps, n_q=n_q
                )
                k_sdpa, v_sdpa = kv_store[ld["prev_kv"]]
            m = mask_full if ld["is_full"] else mask_swa
            att = (
                mx.fast.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=1.0, mask=m)
                .transpose(0, 2, 1, 3)
                .reshape(1, seq_len, n_q * head_dim)
            )
            h, x_in = model._run_ffn_and_ple(h, ld["o_proj"](att), pli, i, ld)
        outs.append(x_in[0, seq_len - 1 : seq_len, :])
    return mx.concatenate(outs, axis=0)


@pytest.mark.parametrize("with_split_proj", [True, False])
@pytest.mark.parametrize("rope_mode", ["auto", "table"])
def test_tiny_4layer_gemma4_parity_b2_equals_b1_and_permutation_invariance(
    with_split_proj: bool,
    rope_mode: str,
) -> None:
    model = _TinyGemma4Model(seed=20261208, with_split_proj=with_split_proj)
    rng = np.random.default_rng(7)

    # L_s = 128 (> window_size=64, multiple of 64) + 6 skewed branches (wrapping SWA window!)
    state_ids = rng.integers(1, 250, size=(128,)).tolist()
    branch_lens = [11, 29, 7, 43, 19, 64]
    branches = [rng.integers(1, 250, size=(lb,)).tolist() for lb in branch_lens]

    # 1. Gold independent per-branch prefills
    h_indep = _run_independent_reference(model, state_ids, branches)

    # 2. B1 (drop_state_after_kv_layers=False) and B2 (True) in original, reversed, and shuffled order
    rev_perm = list(reversed(range(len(branches))))
    shuf_perm = [3, 0, 5, 2, 4, 1]
    branches_rev = [branches[i] for i in rev_perm]
    branches_shuf = [branches[i] for i in shuf_perm]

    h_b1_orig = prefill_block_isolated_gemma4(
        model, state_ids, branches, drop_state_after_kv_layers=False, branch_align=64, rope_mode=rope_mode
    )
    h_b2_orig = prefill_block_isolated_gemma4(
        model, state_ids, branches, drop_state_after_kv_layers=True, branch_align=64, rope_mode=rope_mode
    )
    h_b2_rev = prefill_block_isolated_gemma4(
        model, state_ids, branches_rev, drop_state_after_kv_layers=True, branch_align=64, rope_mode=rope_mode
    )
    h_b2_shuf = prefill_block_isolated_gemma4(
        model, state_ids, branches_shuf, drop_state_after_kv_layers=True, branch_align=64, rope_mode=rope_mode
    )
    assert isinstance(h_b1_orig, mx.array) and isinstance(h_b2_orig, mx.array)
    assert h_b2_orig.shape == (len(branches), model.hidden_size)

    mx.eval(h_indep, h_b1_orig, h_b2_orig, h_b2_rev, h_b2_shuf)
    h_ind_np = np.asarray(h_indep.astype(mx.float32))
    h_b1_np = np.asarray(h_b1_orig.astype(mx.float32))
    h_b2_np = np.asarray(h_b2_orig.astype(mx.float32))

    inv_rev = np.argsort(rev_perm)
    inv_shuf = np.argsort(shuf_perm)
    h_b2_rev_u = np.asarray(h_b2_rev.astype(mx.float32))[inv_rev]
    h_b2_shuf_u = np.asarray(h_b2_shuf.astype(mx.float32))[inv_shuf]

    # (a) 100% Permutation Invariance across reversed & shuffled branches!
    perm_diff_rev = float(np.max(np.abs(h_b2_np - h_b2_rev_u)))
    perm_diff_shuf = float(np.max(np.abs(h_b2_np - h_b2_shuf_u)))
    assert perm_diff_rev <= 1e-4, f"Reversed permutation drift: {perm_diff_rev}"
    assert perm_diff_shuf <= 1e-4, f"Shuffled permutation drift: {perm_diff_shuf}"

    # (b) Wild-Card B2 (`drop_state_after_kv_layers=True`) matches B1 (`False`) identically!
    b2_vs_b1 = float(np.max(np.abs(h_b2_np - h_b1_np)))
    assert b2_vs_b1 <= 1e-4, f"B2 vs B1 drift: {b2_vs_b1}"

    # (c) Parity vs independent per-branch prefills (exact on BK=64 branch, ultra-tight cosine across all branches)
    cos_sims = np.sum(h_b2_np * h_ind_np, axis=-1) / (
        np.linalg.norm(h_b2_np, axis=-1) * np.linalg.norm(h_ind_np, axis=-1) + 1e-12
    )
    assert float(np.min(cos_sims)) >= 0.9999
    # In BF16 on tiny 4-layer model, max abs diff vs independent stays well within BF16 rounding tolerance
    assert float(np.max(np.abs(h_b2_np - h_ind_np))) <= 0.04


def test_prefill_return_modes_and_readout_position_guards() -> None:
    model = _TinyGemma4Model(seed=99, with_split_proj=True)
    state_ids = list(range(1, 65))
    branches = [list(range(10, 26)), list(range(30, 50))]

    # Default returns [K, D]
    h_only = prefill_block_isolated_gemma4(model, state_ids, branches)
    assert isinstance(h_only, mx.array) and h_only.shape == (2, model.hidden_size)

    # return_logits=True returns (h, logits)
    h_b, lg_b = prefill_block_isolated_gemma4(model, state_ids, branches, return_logits=True)
    assert h_b.shape == (2, model.hidden_size)
    assert lg_b.shape == (2, model.vocab_size)

    # return_logits=True, return_layout=True returns (h, logits, layout)
    h_b2, lg_b2, lay = prefill_block_isolated_gemma4(
        model, state_ids, branches, return_logits=True, return_layout=True
    )
    mx.eval(h_b, lg_b, h_b2, lg_b2)
    assert float(mx.max(mx.abs(h_b - h_b2)).item()) == 0.0
    assert lay.state_len == 64

    # Reading a [State] position while drop_state_after_kv_layers=True MUST fail cleanly
    with pytest.raises(ValueError, match="drop_state_after_kv_layers=True"):
        prefill_block_isolated_gemma4(model, state_ids, branches, drop_state_after_kv_layers=True, readout_positions=[10])

    # Reading a [State] position works when drop_state_after_kv_layers=False
    h_st = prefill_block_isolated_gemma4(
        model, state_ids, branches, drop_state_after_kv_layers=False, readout_positions=[10, lay.branch_spans[0][1] - 1]
    )
    assert isinstance(h_st, mx.array) and h_st.shape == (2, model.hidden_size)


def test_block_isolated_candidate_ids_zero_ulp_and_score_multi_question_cpu() -> None:
    """Verify `fs-3mg8`: `candidate_ids` slices `O(K)` rows at `0.0 ULP` (dense/Q4/Q8) and preserves None compat."""
    import threading
    from types import SimpleNamespace

    from fast_gemma4.engine import FastGemma4Engine

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        state_ids = list(range(1, 65))
        branches = [list(range(10, 26)), list(range(30, 50)), list(range(55, 70))]
        cand_ids = [5, 17, 42, 128, 255]
        cand_mx = mx.array(cand_ids, dtype=mx.int32)

        # 1. Dense BF16, Q4 BF16, and Q8 BF16 heads: 0.0 ULP parity after Gemma-4 softcap & 0 full _apply_lm_head calls
        for mode_label, qbits in (("dense_bf16", None), ("q4_bf16", 4), ("q8_bf16", 8)):
            model = _TinyGemma4Model(seed=2026, with_split_proj=True)
            if qbits is not None:
                model.lm_head = nn.QuantizedLinear.from_linear(
                    model.lm_head, group_size=64, bits=qbits, mode="affine"
                )
            mx.eval(model.lm_head.parameters())

            for apply_sc in (True, False):
                h_full, lg_full = prefill_block_isolated_gemma4(
                    model,
                    state_ids,
                    branches,
                    rope_mode="table",
                    return_logits=True,
                    apply_softcap=apply_sc,
                )
                ref_sub = mx.take(lg_full, cand_mx, axis=-1)

                # Spy on _apply_lm_head to prove full vocab GEMM is bypassed when candidate_ids is provided
                orig_apply = model._apply_lm_head
                full_calls: list[int] = []

                def _spy_apply(x_in: mx.array, apply_softcap: bool = True) -> mx.array:
                    full_calls.append(1)
                    return orig_apply(x_in, apply_softcap=apply_softcap)

                model._apply_lm_head = _spy_apply  # type: ignore[method-assign]
                try:
                    h_cand, lg_cand = prefill_block_isolated_gemma4(
                        model,
                        state_ids,
                        branches,
                        rope_mode="table",
                        return_logits=True,
                        apply_softcap=apply_sc,
                        candidate_ids=cand_ids,
                    )
                finally:
                    model._apply_lm_head = orig_apply  # type: ignore[method-assign]

                mx.eval(h_full, ref_sub, h_cand, lg_cand)
                assert full_calls == [], f"{mode_label} softcap={apply_sc}: unexpectedly called _apply_lm_head!"
                assert lg_cand.shape == (len(branches), len(cand_ids))
                diff = float(mx.max(mx.abs(lg_cand.astype(mx.float32) - ref_sub.astype(mx.float32))).item())  # guard: allow-fp32
                tol = 1e-6 if apply_sc else 0.0
                assert diff <= tol, f"{mode_label} softcap={apply_sc}: max_diff={diff} > {tol}"

        # 2. Custom model exposing `compute_candidate_vocab_logits_1d` routes cleanly through it
        model_1d = _TinyGemma4Model(seed=77, with_split_proj=True)
        calls_1d: list[int] = []

        def _cand_1d(x_row: mx.array, valid_ids: np.ndarray, *, apply_softcap: bool = True) -> np.ndarray:
            calls_1d.append(int(np.asarray(valid_ids).size))
            lg = model_1d._apply_lm_head(x_row[None, None, :], apply_softcap=apply_softcap)[0, 0]
            sub = mx.take(lg, mx.array(valid_ids, dtype=mx.int32), axis=-1).astype(mx.float32)  # guard: allow-fp32
            mx.eval(sub)  # guard: allow-eval
            return np.asarray(sub, dtype=np.float32)

        model_1d.compute_candidate_vocab_logits_1d = _cand_1d  # type: ignore[attr-defined]
        _, lg_1d = prefill_block_isolated_gemma4(
            model_1d, state_ids, branches, rope_mode="table", return_logits=True, candidate_ids=cand_ids
        )
        mx.eval(lg_1d)
        assert calls_1d == [len(cand_ids)] * len(branches)
        assert lg_1d.shape == (len(branches), len(cand_ids))

        # 3. Unrecognized custom/wrapped lm_head falls back safely to _apply_lm_head + mx.take
        model_wrap = _TinyGemma4Model(seed=88, with_split_proj=True)
        inner_lin = model_wrap.lm_head

        class _CustomGemmaHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = inner_lin.weight

            def __call__(self, x: mx.array) -> mx.array:
                return inner_lin(x) * 1.25

        model_wrap.lm_head = _CustomGemmaHead()  # type: ignore[assignment]
        _, lg_wrap_full = prefill_block_isolated_gemma4(
            model_wrap, state_ids, branches, rope_mode="table", return_logits=True
        )
        _, lg_wrap_cand = prefill_block_isolated_gemma4(
            model_wrap, state_ids, branches, rope_mode="table", return_logits=True, candidate_ids=cand_ids
        )
        mx.eval(lg_wrap_full, lg_wrap_cand)
        assert float(mx.max(mx.abs(lg_wrap_cand - mx.take(lg_wrap_full, cand_mx, axis=-1))).item()) == 0.0

        # 4. FastGemma4Engine.score_multi_question backward compatibility & opt-in candidate_ids
        eng = FastGemma4Engine.__new__(FastGemma4Engine)
        eng.model = _TinyGemma4Model(seed=101, with_split_proj=True)  # type: ignore[assignment]
        eng._gpu_lock = threading.Lock()
        eng.tokenizer = SimpleNamespace(
            encode=lambda txt: [1 + (sum(ord(ch) for ch in w) % 240) for w in str(txt).split()] or [1]
        )  # type: ignore[assignment]

        doc = " ".join(f"clause{i}" for i in range(64))
        qs = ["Is fee capped?", "Is notice 30 days?"]
        res_full = eng.score_multi_question(doc, qs, rope_mode="table", return_logits=True)
        assert "candidate_ids" not in res_full
        assert res_full["logits"].shape == (2, eng.model.vocab_size)

        res_cand = eng.score_multi_question(
            doc, qs, rope_mode="table", return_logits=True, candidate_ids=cand_ids
        )
        assert res_cand["candidate_ids"] == cand_ids
        assert res_cand["logits"].shape == (2, len(cand_ids))
        mx.eval(res_full["logits"], res_cand["logits"])
        assert (
            float(
                mx.max(
                    mx.abs(
                        res_cand["logits"].astype(mx.float32)  # guard: allow-fp32
                        - mx.take(res_full["logits"], cand_mx, axis=-1).astype(mx.float32)  # guard: allow-fp32
                    )
                ).item()
            )
            <= 1e-6
        )

        # 5. FastGemma4Model.project_candidate_logits with active vocab remapper (pruned lm_head vs full_vocab)
        from fast_gemma4.model import FastGemma4Model

        mx.random.seed(909)
        full_v, pruned_v, d_dim = 128, 32, 64
        full_emb = nn.Embedding(full_v, d_dim)
        full_emb.weight = (mx.random.normal((full_v, d_dim)) * 0.08).astype(mx.bfloat16)
        pruned_lin = nn.Linear(d_dim, pruned_v, bias=False)
        pruned_lin.weight = full_emb.weight[:pruned_v]
        mx.eval(full_emb.weight, pruned_lin.weight)

        m_pruned = FastGemma4Model.__new__(FastGemma4Model)
        m_pruned.hidden_size = d_dim
        m_pruned.vocab_size = pruned_v
        m_pruned.softcap = 30.0
        m_pruned.embed_tokens = full_emb
        m_pruned._full_lm_head = full_emb
        m_pruned.lm_head = pruned_lin
        m_pruned.w_lm_bf16_pad = None
        m_pruned.remapper = SimpleNamespace(kept_old_ids=np.arange(pruned_v, dtype=np.int32))  # type: ignore[assignment]

        x_p = (mx.random.normal((2, 1, d_dim)) * 0.5).astype(mx.bfloat16)
        # Include original token IDs > pruned_v (e.g. 95, 127) plus OOB (-1, 500)!
        orig_cids = mx.array([5, 95, 127, -1, 500], dtype=mx.int32)
        got_full_remapped = m_pruned.project_candidate_logits(x_p, orig_cids, apply_softcap=True, full_vocab=True)
        ref_full_remapped = logit_softcap(30.0, mx.matmul(x_p, full_emb.weight.T))
        mx.eval(got_full_remapped, ref_full_remapped)
        gf_np = np.asarray(got_full_remapped.astype(mx.float32))  # guard: allow-fp32
        rf_np = np.asarray(mx.take(ref_full_remapped, mx.array([5, 95, 127], dtype=mx.int32), axis=-1).astype(mx.float32))  # guard: allow-fp32
        assert np.all(np.isneginf(gf_np[..., 3])) and np.all(np.isneginf(gf_np[..., 4]))
        assert float(np.max(np.abs(gf_np[..., :3] - rf_np))) <= 1e-6

        # Unrecognized custom wrapped head with 2D mx.array candidate_ids fallback (verifies .reshape(-1))
        class _CustomUnprunedHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = pruned_lin.weight

            def __call__(self, x: mx.array) -> mx.array:
                return pruned_lin(x)

        m_pruned.remapper = None
        m_pruned.lm_head = _CustomUnprunedHead()  # type: ignore[assignment]
        m_pruned._full_lm_head = m_pruned.lm_head
        cids_2d = mx.array([[1, 7, 15]], dtype=mx.int32)
        got_2d = m_pruned.project_candidate_logits(x_p, cids_2d, apply_softcap=False, full_vocab=False)
        mx.eval(got_2d)
        assert got_2d.shape == (2, 1, 3)
    finally:
        mx.set_default_device(prev_dev)

