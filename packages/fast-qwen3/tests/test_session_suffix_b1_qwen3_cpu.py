"""Pure-CPU verification suite for `fs-28m1` Part 2 (`fast-qwen3` `B == 1` `SessionSuffixTree` + exact verify + `keep_from_col`).

Exercises the real promoted symbols in `fast_qwen3.model`, `fast_qwen3.mtp_drafter`, and `fast_qwen3.engine` strictly on CPU:
  1. Strict `B == 1` dense-only dispatch guard (`should_use_session_suffix_b1_qwen`), excluding `B > 1`, MoE, `<= 0.8B` auto,
     `temperature > 0`, `speculative=False`, `collect_telemetry=True`, and active native MTP.
  2. Apple10 `q_len * GQA <= 32` SDPA guard (`should_use_apple10_force_fused_sdpa` + `GrowingKVCache.attend` spy).
  3. `exact_verify_context(True)` bit-exact `0.0` ULP parity (`T = 2..8` vs sequential `T = 1`) across GDN + full-attention layers,
     dense BF16 and 4-bit quantized weights, tied and untied `lm_head`, and `bf16` / `q8` / `q4_quarot` KV caches, plus
     `DeltaSlotCache.rollback_to_accepted` continuation parity.
  4. `FastQwen3Model.forward_hidden(..., keep_from_col=k)` bit-exact parity AND verified pre-`norm` slice skip.
  5. `verify_draft_sequence_b1(..., pick_token_gpu_fn=..., exact_verify=True)` zero-full-copy greedy parity across `0, 1, 3, 7`
     accepted drafts.
  6. `FastQwen3Engine` lazy 0-byte-at-boot session LRU registry (`get_or_create_session_drafter`, LRU eviction, `<= 4 MiB` cap,
     `clear_session_drafters`, `reset_session_drafters`, `_on_memory_shed`, `close()`, ephemeral tenant isolation).
  7. End-to-end `FastQwen3Engine.generate` / `generate_batch` multi-turn `session_id` reuse + tail sealing, cold-prose `K=0`
     adaptive fallback, real `llguidance` JSON grammar parity (`allow_ff_jump=False` exact + `allow_ff_jump=True` opt-in jump),
     `MtpCircuitBreaker` fallback from native MTP to `SessionSuffixTree`, and strict bypass on `B > 1`, MoE, and `temp > 0`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import types
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

import fast_qwen3.engine as q3_engine_mod
import fast_qwen3.model as q3_model_mod
from fast_qwen3 import (
    FastQwen3Engine,
    FastQwen3Model,
    FastQwen3Tokenizer,
    Qwen3Config,
    Qwen3MtpDrafter,
    verify_draft_sequence_b1,
)
from fast_qwen3.engine import should_use_session_suffix_b1_qwen
from fast_qwen3.model import (
    DeltaSlotCache,
    GrowingKVCache,
    exact_verify_context,
    should_use_apple10_force_fused_sdpa,
)
from fast_shared.suffix_drafter import SessionSuffixTree


# ---------------------------------------------------------------------------
# Self-Contained CPU Tokenizer & Synthetic Model Builders
# ---------------------------------------------------------------------------


def _make_byte_tokenizer(tmp_path: Path) -> FastQwen3Tokenizer:
    vocab: dict[str, int] = {}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)

    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    specials = [
        AddedToken("<|endoftext|>", special=True),
        AddedToken("<|im_start|>", special=True),
        AddedToken("<|im_end|>", special=True),
        AddedToken("<think>", special=True),
        AddedToken("</think>", special=True),
    ]
    while len(vocab) + len(specials) < 320:
        specials.append(AddedToken(f"<|extra_{len(specials)}|>", special=True))
    tok.add_special_tokens(specials)

    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    return FastQwen3Tokenizer(tok_path, full_vocab_size=tok.get_vocab_size(with_added_tokens=True))


def _make_hybrid_cfg(
    *,
    vocab_size: int = 320,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    head_dim: int = 64,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    tie: bool = True,
    is_moe: bool = False,
) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        tie_word_embeddings=tie,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["linear_attention", "full_attention"],
        num_experts=4 if is_moe else 0,
        num_experts_per_tok=2 if is_moe else 0,
        moe_intermediate_size=128 if is_moe else 0,
        shared_expert_intermediate_size=128 if is_moe else 0,
    )


def _make_synthetic_weights(cfg: Qwen3Config, *, seed: int = 37, include_mtp: bool = False) -> dict[str, mx.array]:
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return (mx.ones((dim,), dtype=mx.float32) + mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16)  # guard: allow-fp32

    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": r_n(h),
    }
    if not cfg.tie_word_embeddings:
        w["lm_head.weight"] = r_w(v, h)

    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        w[f"{px}.input_layernorm.weight"] = r_n(h)
        w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(
                mx.bfloat16
            )
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)

        if cfg.is_moe:
            mpx = f"{px}.mlp"
            ne = cfg.num_experts
            mi = cfg.moe_intermediate_size
            si = cfg.shared_expert_intermediate_size
            w[f"{mpx}.gate.weight"] = r_w(ne, h)
            w[f"{mpx}.shared_expert_gate.weight"] = r_w(1, h)
            w[f"{mpx}.shared_expert.gate_proj.weight"] = r_w(si, h)
            w[f"{mpx}.shared_expert.up_proj.weight"] = r_w(si, h)
            w[f"{mpx}.shared_expert.down_proj.weight"] = r_w(h, si)
            w[f"{mpx}.experts.gate_up_proj"] = (mx.random.normal((ne, 2 * mi, h)) * 0.03).astype(mx.bfloat16)
            w[f"{mpx}.experts.down_proj"] = (mx.random.normal((ne, h, mi)) * 0.03).astype(mx.bfloat16)
        else:
            mpx = f"{px}.mlp"
            w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
            w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
            w[f"{mpx}.down_proj.weight"] = r_w(h, inter)

    if include_mtp:
        w["mtp.pre_fc_norm_embedding.weight"] = r_n(h)
        w["mtp.pre_fc_norm_hidden.weight"] = r_n(h)
        w["mtp.fc.weight"] = r_w(h, 2 * h)
        w["mtp.norm.weight"] = r_n(h)
        w["mtp.layers.0.input_layernorm.weight"] = r_n(h)
        w["mtp.layers.0.post_attention_layernorm.weight"] = r_n(h)
        w["mtp.layers.0.self_attn.q_proj.weight"] = r_w(2 * q_dim, h)
        w["mtp.layers.0.self_attn.k_proj.weight"] = r_w(kv_dim, h)
        w["mtp.layers.0.self_attn.v_proj.weight"] = r_w(kv_dim, h)
        w["mtp.layers.0.self_attn.o_proj.weight"] = r_w(h, q_dim)
        w["mtp.layers.0.self_attn.q_norm.weight"] = r_n(cfg.head_dim)
        w["mtp.layers.0.self_attn.k_norm.weight"] = r_n(cfg.head_dim)
        w["mtp.layers.0.mlp.gate_proj.weight"] = r_w(inter, h)
        w["mtp.layers.0.mlp.up_proj.weight"] = r_w(inter, h)
        w["mtp.layers.0.mlp.down_proj.weight"] = r_w(h, inter)

    return w


class _ScriptedQwenModel:
    """Deterministic CPU mock of `FastQwen3Model` with prefix-tracking cache and `keep_from_col` spy."""

    def __init__(
        self,
        vocab_size: int,
        predict_fn: Callable[[list[int]], int],
        *,
        hidden_size: int = 2560,
        is_moe: bool = False,
    ) -> None:
        self.cfg = types.SimpleNamespace(
            head_dim=64,
            hidden_size=int(hidden_size),
            is_moe=bool(is_moe),
            linear_conv_kernel_dim=4,
            num_hidden_layers=1,
            layer_types=["full_attention"],
        )
        self.model_dir = None
        self.vocab_remap = None
        self.vocab_n = int(vocab_size)
        self.has_full_vocab_fallback = False
        self._predict_fn = predict_fn
        self.forward_calls = 0
        self.keep_from_col_calls: list[tuple[int, int]] = []
        self._pred_table: dict[int, int] = {}
        self._next_tag = 1

    def make_cache(self, *, kv_step: int = 256, kv_i8: bool | str = False, batch_size: int = 1, **_kw: Any) -> list[Any]:
        cache = GrowingKVCache(step=kv_step, kv_i8=kv_i8)
        cache._mock_history = [[] for _ in range(int(batch_size))]  # type: ignore[attr-defined]
        return [cache]

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: list[Any],
        *,
        keep_from_col: int = 0,
        **_kw: Any,
    ) -> mx.array:
        self.forward_calls += 1
        b, s = int(input_ids.shape[0]), int(input_ids.shape[1])
        c0 = cache[0]
        prev_off = int(c0.offset)
        hist_rows: list[list[int]] = getattr(c0, "_mock_history", [[] for _ in range(b)])
        ids_np = np.asarray(input_ids, dtype=np.int32)
        k_dummy = mx.zeros((b, 1, s, 64), dtype=mx.bfloat16)
        v_dummy = mx.zeros((b, 1, s, 64), dtype=mx.bfloat16)
        c0.update_and_fetch(k_dummy, v_dummy)

        kfc = max(0, min(int(keep_from_col), s - 1)) if s > 0 else 0
        if kfc > 0:
            self.keep_from_col_calls.append((s, kfc))

        out_s = s - kfc
        h_arr = np.zeros((b, out_s, 16), dtype=np.float32)
        # Sync mock history to exact cache offset (handles speculative rewind cleanly!).
        for r in range(b):
            hist = hist_rows[r][:prev_off]
            row_preds: list[int] = []
            for pos in range(s):
                hist.append(int(ids_np[r, pos]))
                row_preds.append(int(self._predict_fn(hist, prev_off, s, pos)))
            hist_rows[r] = hist
            for out_idx, pos in enumerate(range(kfc, s)):
                nxt = int(row_preds[pos])
                # Encode exact integer token ID across two 7-bit BF16-exact lanes (0..127 -> 0.0 ULP rounding).
                h_arr[r, out_idx, 0] = float(nxt & 0x7F)
                h_arr[r, out_idx, 1] = float((nxt >> 7) & 0x7F)
        c0._mock_history = hist_rows  # type: ignore[attr-defined]
        return mx.array(h_arr, dtype=mx.bfloat16)

    def project_logits(self, h: mx.array, full_vocab: bool = False) -> mx.array:
        _ = full_vocab
        b, s, _ = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
        out = np.full((b, s, self.vocab_n), -20.0, dtype=np.float32)
        h_np = np.asarray(h.astype(mx.float32))  # guard: allow-fp32 (CPU mock token readback)
        for r in range(b):
            for pos in range(s):
                lo = int(round(float(h_np[r, pos, 0])))
                hi = int(round(float(h_np[r, pos, 1])))
                nxt = (hi << 7) | lo
                if 0 <= nxt < self.vocab_n:
                    out[r, pos, nxt] = 15.0
        return mx.array(out, dtype=mx.bfloat16)


def _sha_tokens(toks: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(t)) for t in toks).encode("ascii")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Strict B == 1 Dense Dispatch Guard
# ---------------------------------------------------------------------------


def test_should_use_session_suffix_b1_qwen_dispatch_matrix() -> None:
    dense_4b = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=False, hidden_size=2560))
    dense_9b = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=False, hidden_size=4096))
    dense_08b = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=False, hidden_size=1024))
    moe_35b = types.SimpleNamespace(cfg=types.SimpleNamespace(is_moe=True, hidden_size=2048))

    # Auto mode: enabled for dense >= 2B (`hidden_size >= 2048`) at B == 1 greedy without native MTP.
    assert should_use_session_suffix_b1_qwen(dense_4b, batch_size=1, temperature=0.0, speculative=None) is True
    assert should_use_session_suffix_b1_qwen(dense_9b, batch_size=1, temperature=0.0, speculative=None) is True

    # <= 0.8B (`hidden_size < 2048`) stays OFF in auto mode unless explicitly opted in.
    assert should_use_session_suffix_b1_qwen(dense_08b, batch_size=1, temperature=0.0, speculative=None) is False
    assert should_use_session_suffix_b1_qwen(dense_08b, batch_size=1, temperature=0.0, speculative=True) is True
    assert (
        should_use_session_suffix_b1_qwen(
            dense_08b, batch_size=1, temperature=0.0, speculative=None, has_session_context=True
        )
        is True
    )

    # Hard fences: B > 1, MoE, temp > 0, speculative=False, native MTP, telemetry ALWAYS return False.
    for bad_b in (0, 2, 4, 8):
        assert (
            should_use_session_suffix_b1_qwen(
                dense_4b, batch_size=bad_b, temperature=0.0, speculative=True, has_session_context=True
            )
            is False
        )
    assert (
        should_use_session_suffix_b1_qwen(
            moe_35b, batch_size=1, temperature=0.0, speculative=True, has_session_context=True
        )
        is False
    )
    assert (
        should_use_session_suffix_b1_qwen(
            dense_4b, batch_size=1, temperature=0.2, speculative=True, has_session_context=True
        )
        is False
    )
    assert (
        should_use_session_suffix_b1_qwen(
            dense_4b, batch_size=1, temperature=0.0, speculative=False, has_session_context=True
        )
        is False
    )
    assert (
        should_use_session_suffix_b1_qwen(
            dense_4b, batch_size=1, temperature=0.0, speculative=True, has_native_mtp=True
        )
        is False
    )
    assert (
        should_use_session_suffix_b1_qwen(
            dense_4b, batch_size=1, temperature=0.0, speculative=True, collect_telemetry=True
        )
        is False
    )


# ---------------------------------------------------------------------------
# 2. Apple10 `q_len * GQA <= 32` SDPA Guard
# ---------------------------------------------------------------------------


def test_apple10_force_fused_sdpa_guard_logic_and_cache_attend_spy(monkeypatch: pytest.MonkeyPatch) -> None:
    q_8_g4 = mx.zeros((1, 16, 8, 256), dtype=mx.bfloat16)
    k_g4 = mx.zeros((1, 4, 16, 256), dtype=mx.bfloat16)
    q_9_g4 = mx.zeros((1, 16, 9, 256), dtype=mx.bfloat16)
    q_4_g8 = mx.zeros((1, 16, 4, 256), dtype=mx.bfloat16)
    q_5_g8 = mx.zeros((1, 16, 5, 256), dtype=mx.bfloat16)
    k_g8 = mx.zeros((1, 2, 16, 256), dtype=mx.bfloat16)
    q_d128 = mx.zeros((1, 16, 4, 128), dtype=mx.bfloat16)
    k_d128 = mx.zeros((1, 4, 16, 128), dtype=mx.bfloat16)

    # Disabled flag -> always False
    assert should_use_apple10_force_fused_sdpa(False, q_8_g4, k_g4) is False

    # Force GPU device branch to verify exact boundary `q_len * GQA <= 32` & `D == 256`
    monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.gpu))
    assert should_use_apple10_force_fused_sdpa(True, q_8_g4, k_g4) is True  # 8 * 4 == 32
    assert should_use_apple10_force_fused_sdpa(True, q_9_g4, k_g4) is False  # 9 * 4 == 36 > 32
    assert should_use_apple10_force_fused_sdpa(True, q_4_g8, k_g8) is True  # 4 * 8 == 32
    assert should_use_apple10_force_fused_sdpa(True, q_5_g8, k_g8) is False  # 5 * 8 == 40 > 32
    assert should_use_apple10_force_fused_sdpa(True, q_d128, k_d128) is False  # D != 256

    # CPU device -> always False
    monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.cpu))
    assert should_use_apple10_force_fused_sdpa(True, q_8_g4, k_g4) is False

    # Spy directly on GrowingKVCache.attend -> `mx.fast.scaled_dot_product_attention`
    monkeypatch.setattr(mx, "default_device", lambda: mx.Device(mx.gpu))
    seen_force_fused: list[bool] = []

    def _spy_sdpa(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask: Any = None, force_fused: bool = False) -> mx.array:
        _ = k, v, scale, mask
        seen_force_fused.append(bool(force_fused))
        return mx.zeros_like(q)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", _spy_sdpa)
    kv = GrowingKVCache(step=64, kv_i8="bf16")
    _ = kv.attend(
        q_8_g4,
        mx.zeros((1, 4, 8, 256), dtype=mx.bfloat16),
        mx.zeros((1, 4, 8, 256), dtype=mx.bfloat16),
        scale=1.0 / 16.0,
        mask="causal",
        use_apple10_force_fused=True,
    )
    _ = kv.attend(
        q_9_g4,
        mx.zeros((1, 4, 9, 256), dtype=mx.bfloat16),
        mx.zeros((1, 4, 9, 256), dtype=mx.bfloat16),
        scale=1.0 / 16.0,
        mask="causal",
        use_apple10_force_fused=True,
    )
    assert seen_force_fused == [True, False]


# ---------------------------------------------------------------------------
# 3. `exact_verify_context(True)` Bit-Exact 0.0 ULP Parity (`T=2..8` vs `T=1`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("quant_bits", "tie", "kv_mode"),
    [
        (None, True, "bf16"),
        (None, False, "bf16"),
        (4, True, "bf16"),
        (4, False, "bf16"),
        (4, True, "q8"),
        (4, True, "q4_quarot"),
    ],
)
def test_exact_verify_context_bit_exact_vs_sequential_l1_and_gdn_rollback(
    quant_bits: int | None,
    tie: bool,
    kv_mode: str,
) -> None:
    """Verify multi-token `T=8` under `exact_verify_context(True)` matches sequential `T=1` bit-for-bit (`0.0` ULP)."""
    cfg = _make_hybrid_cfg(vocab_size=128, hidden_size=128, intermediate_size=256, head_dim=64, tie=tie)
    w = _make_synthetic_weights(cfg, seed=101 + (quant_bits or 0) + (17 if tie else 0))
    model = FastQwen3Model(cfg, w, quantize_bf16_bits=quant_bits)

    prompt = [5, 19, 42, 7, 13, 61, 3, 29, 88]
    verify_toks = [11, 22, 33, 44, 55, 66, 77, 88]  # L_q = 8 (1 root + 7 drafts)
    follow_tok = 99

    # Reference sequential T=1 cache
    cache_ref = model.make_cache(kv_step=64, kv_i8=kv_mode)
    _ = model.forward_hidden(mx.array([prompt], dtype=mx.int32), cache_ref)
    ref_h_steps: list[mx.array] = []
    ref_l_steps: list[mx.array] = []
    for t in verify_toks:
        hs = model.forward_hidden(mx.array([[t]], dtype=mx.int32), cache_ref)
        ls = model.project_logits(hs)
        ref_h_steps.append(hs)
        ref_l_steps.append(ls)
    ref_h = mx.concatenate(ref_h_steps, axis=1)
    ref_l = mx.concatenate(ref_l_steps, axis=1)

    # Multi-token exact verify pass (`T=8`)
    cache_ver = model.make_cache(kv_step=64, kv_i8=kv_mode)
    _ = model.forward_hidden(mx.array([prompt], dtype=mx.int32), cache_ver)
    for entry in cache_ver:
        if isinstance(entry, DeltaSlotCache):
            entry.record_verify_trace = True
    with exact_verify_context(True):
        ver_h = model.forward_hidden(
            mx.array([verify_toks], dtype=mx.int32),
            cache_ver,
            exact_order=True,
        )
        ver_l = model.project_logits(ver_h)
    mx.eval(ref_h, ref_l, ver_h, ver_l)

    diff_h = float(mx.max(mx.abs(ver_h.astype(mx.float32) - ref_h.astype(mx.float32))).item())  # guard: allow-fp32
    diff_l = float(mx.max(mx.abs(ver_l.astype(mx.float32) - ref_l.astype(mx.float32))).item())  # guard: allow-fp32
    assert diff_h == 0.0, f"Hidden drift {diff_h} for quant={quant_bits}, tie={tie}, kv={kv_mode}"
    assert diff_l == 0.0, f"Logits drift {diff_l} for quant={quant_bits}, tie={tie}, kv={kv_mode}"

    # Verify DeltaSlotCache + GrowingKVCache exact rollback after partial acceptance (`n_accept = 3` -> keep 4 tokens)
    n_keep = 4
    cache_rb_ref = model.make_cache(kv_step=64, kv_i8=kv_mode)
    _ = model.forward_hidden(mx.array([prompt], dtype=mx.int32), cache_rb_ref)
    for t in verify_toks[:n_keep]:
        _ = model.forward_hidden(mx.array([[t]], dtype=mx.int32), cache_rb_ref)
    h_next_ref = model.forward_hidden(mx.array([[follow_tok]], dtype=mx.int32), cache_rb_ref)
    l_next_ref = model.project_logits(h_next_ref)

    for entry in cache_ver:
        if isinstance(entry, DeltaSlotCache):
            entry.rollback_to_accepted(n_keep, cfg.linear_conv_kernel_dim, exact_order=True)
        else:
            entry.rewind_to(len(prompt) + n_keep)
    h_next_ver = model.forward_hidden(mx.array([[follow_tok]], dtype=mx.int32), cache_ver)
    l_next_ver = model.project_logits(h_next_ver)
    mx.eval(h_next_ref, l_next_ref, h_next_ver, l_next_ver)

    assert float(mx.max(mx.abs(h_next_ver.astype(mx.float32) - h_next_ref.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32
    assert float(mx.max(mx.abs(l_next_ver.astype(mx.float32) - l_next_ref.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32


# ---------------------------------------------------------------------------
# 4. `keep_from_col` Slice Skip Before `final_norm` & `lm_head`
# ---------------------------------------------------------------------------


def test_forward_hidden_keep_from_col_exact_and_skips_final_norm_rows() -> None:
    cfg = _make_hybrid_cfg(vocab_size=128, hidden_size=128, intermediate_size=256, head_dim=64, tie=False)
    w = _make_synthetic_weights(cfg, seed=71)
    model = FastQwen3Model(cfg, w, quantize_bf16_bits=4)

    prompt = [4, 8, 15, 16]
    ff_span = [23, 42, 7, 9, 12, 31]

    c_full = model.make_cache(kv_step=64)
    c_jump = model.make_cache(kv_step=64)
    _ = model.forward_hidden(mx.array([prompt], dtype=mx.int32), c_full)
    _ = model.forward_hidden(mx.array([prompt], dtype=mx.int32), c_jump)

    h_full = model.forward_hidden(mx.array([ff_span], dtype=mx.int32), c_full)
    l_full = model.project_logits(h_full[:, -1:, :])

    norm_shapes: list[tuple[int, ...]] = []
    orig_norm = model.norm

    def _spy_norm(x: mx.array) -> mx.array:
        norm_shapes.append(tuple(int(d) for d in x.shape))
        return orig_norm(x)

    model.norm = _spy_norm  # type: ignore[assignment]
    try:
        h_jump = model.forward_hidden(mx.array([ff_span], dtype=mx.int32), c_jump, keep_from_col=len(ff_span) - 1)
        l_jump = model.project_logits(h_jump)
    finally:
        model.norm = orig_norm

    mx.eval(h_full, l_full, h_jump, l_jump)
    assert norm_shapes == [(1, 1, cfg.hidden_size)], f"Expected pre-norm slice to (1,1,D), got {norm_shapes}"
    assert tuple(int(d) for d in h_jump.shape) == (1, 1, cfg.hidden_size)
    assert float(mx.max(mx.abs(h_jump.astype(mx.float32) - h_full[:, -1:, :].astype(mx.float32))).item()) == 0.0  # guard: allow-fp32
    assert float(mx.max(mx.abs(l_jump.astype(mx.float32) - l_full.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32

    # Also check `FastQwen3Model.__call__(..., keep_from_col=...)`
    c_call_full = model.make_cache(kv_step=64)
    c_call_jump = model.make_cache(kv_step=64)
    out_full = model(mx.array([ff_span], dtype=mx.int32), c_call_full)
    out_jump = model(mx.array([ff_span], dtype=mx.int32), c_call_jump, keep_from_col=len(ff_span) - 2)
    mx.eval(out_full, out_jump)
    assert tuple(int(d) for d in out_jump.shape) == (1, 2, cfg.vocab_size)
    assert float(mx.max(mx.abs(out_jump.astype(mx.float32) - out_full[:, -2:, :].astype(mx.float32))).item()) == 0.0  # guard: allow-fp32


# ---------------------------------------------------------------------------
# 5. `verify_draft_sequence_b1(..., pick_token_gpu_fn=..., exact_verify=True)`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_agree", [0, 1, 3, 7])
def test_verify_draft_sequence_b1_exact_verify_zero_full_copy_parity(n_agree: int) -> None:
    """Verify `verify_draft_sequence_b1(exact_verify=True, pick_token_gpu_fn=...)` matches `T=1` oracle with 0 full-copy."""
    cfg = _make_hybrid_cfg(vocab_size=128, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    w = _make_synthetic_weights(cfg, seed=211 + n_agree)
    model = FastQwen3Model(cfg, w, quantize_bf16_bits=4)

    prompt = [3, 14, 27, 41, 55]
    root_tok = 9

    # Roll out 8 true greedy tokens via sequential T=1
    c_oracle = model.make_cache(kv_step=64)
    _ = model.forward_hidden(mx.array([prompt], dtype=mx.int32), c_oracle)
    oracle_emitted: list[int] = []
    cur = root_tok
    for _ in range(8):
        hs = model.forward_hidden(mx.array([[cur]], dtype=mx.int32), c_oracle)
        ls = model.project_logits(hs)
        mx.eval(ls)  # guard: allow-eval (CPU oracle rollout)
        nxt = int(mx.argmax(ls[0, 0], axis=-1).item())
        oracle_emitted.append(nxt)
        cur = nxt

    # Build 7 drafts that agree on the first `n_agree` tokens and mismatch at `n_agree` (if < 7)
    drafts = list(oracle_emitted[:7])
    if n_agree < 7:
        drafts[n_agree] = (drafts[n_agree] + 1) % cfg.vocab_size

    c_ver = model.make_cache(kv_step=64)
    _ = model.forward_hidden(mx.array([prompt], dtype=mx.int32), c_ver)

    lazy_calls = 0
    seen_hidden_attr = False

    def _pick_gpu(
        step_i: int,
        top1_idx: int,
        _stats: tuple[float, float, float] | None,
        lazy_logits_fn: Callable[[], np.ndarray],
    ) -> int:
        nonlocal lazy_calls, seen_hidden_attr
        _ = step_i
        if hasattr(lazy_logits_fn, "hidden_1d"):
            seen_hidden_attr = True
        if top1_idx >= 0:
            return int(top1_idx)
        lazy_calls += 1
        return int(np.argmax(lazy_logits_fn()))

    emitted, last_h, n_matched = verify_draft_sequence_b1(
        model,
        c_ver,
        root_tok,
        drafts,
        pick_token_fn=lambda _i, lg: int(np.argmax(lg)),
        pick_token_gpu_fn=_pick_gpu,
        stop_token_ids=frozenset(),
        exact_order=True,
        exact_verify=True,
    )
    assert n_matched == n_agree
    assert emitted == oracle_emitted[: n_agree + 1]
    assert lazy_calls == 0, "Zero full [K+1, V] FP32 D2H copies should happen on unconstrained fast-path"
    assert seen_hidden_attr is True
    assert tuple(int(d) for d in last_h.shape) == (1, n_agree + 1, cfg.hidden_size)

    # Next single step after rollback must match a clean sequential T=1 cache at the same accepted prefix!
    c_cont_ref = model.make_cache(kv_step=64)
    _ = model.forward_hidden(mx.array([prompt], dtype=mx.int32), c_cont_ref)
    for t in [root_tok] + drafts[:n_agree]:
        _ = model.forward_hidden(mx.array([[t]], dtype=mx.int32), c_cont_ref)
    next_tok = emitted[-1]
    h_ref = model.forward_hidden(mx.array([[next_tok]], dtype=mx.int32), c_cont_ref)
    h_ver = model.forward_hidden(mx.array([[next_tok]], dtype=mx.int32), c_ver)
    mx.eval(h_ref, h_ver)
    assert float(mx.max(mx.abs(h_ver.astype(mx.float32) - h_ref.astype(mx.float32))).item()) == 0.0  # guard: allow-fp32


# ---------------------------------------------------------------------------
# 6. Lazy 0-Byte-At-Boot Session LRU Registry & Ephemeral Tenant Isolation
# ---------------------------------------------------------------------------


def test_engine_session_drafter_lazy_lru_lifecycle_and_isolation(tmp_path: Path) -> None:
    tok = _make_byte_tokenizer(tmp_path)
    model = _ScriptedQwenModel(tok.vocab_size, lambda _h, _p, _s, _i: tok.eos_token_id)
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        mtp_drafter=None,
        warmup=False,
        prefix_cache_mb=0,
        session_drafter_max_bytes=256 * 1024,
        max_drafter_sessions=2,
    )
    try:
        # 0 bytes at boot
        assert eng._session_drafters == {}
        assert eng._ephemeral_suffix_drafter is None

        d1 = eng.get_or_create_session_drafter("sess-a")
        d2 = eng.get_or_create_session_drafter("sess-b")
        assert d1 is eng.get_or_create_session_drafter("sess-a")  # refreshes LRU order -> sess-b is oldest
        assert d1.memory_bytes() <= 4 * 1024 * 1024
        assert d2.memory_bytes() <= 256 * 1024

        # Adding 3rd session evicts oldest ("sess-b"), retaining "sess-a" and "sess-c"
        d3 = eng.get_or_create_session_drafter("sess-c")
        assert list(eng._session_drafters.keys()) == ["sess-a", "sess-c"]
        assert eng._session_drafters["sess-c"] is d3

        # Clearing a single session removes only that entry
        assert eng.clear_session_drafters("sess-a") == 1
        assert eng.clear_session_drafters("missing") == 0
        assert list(eng._session_drafters.keys()) == ["sess-c"]

        # Ephemeral drafter resolves with keep_session=False and is cleared by reset_session_drafters & _on_memory_shed
        eph, keep_eph = eng._resolve_session_suffix_drafter()
        assert keep_eph is False
        assert eng._ephemeral_suffix_drafter is eph
        assert eng.reset_session_drafters() == 1
        assert eng._session_drafters == {}
        assert eng._ephemeral_suffix_drafter is None

        # _on_memory_shed reclaims sessions
        _ = eng.get_or_create_session_drafter("sess-shed")
        eng._on_memory_shed()
        assert eng._session_drafters == {}
    finally:
        eng.close()
    assert eng._session_drafters == {}
    assert eng._ephemeral_suffix_drafter is None


# ---------------------------------------------------------------------------
# 7. End-to-End Multi-Turn Session Reuse, Cold Prose K=0, Grammar FF-Jump & Bypass
# ---------------------------------------------------------------------------


def test_engine_multiturn_session_reuse_tail_sealing_and_ephemeral_isolation(tmp_path: Path) -> None:
    """Turn 1 tail commits into `session_id`; Turn 2 cuts verify steps with 100% SHA-256 parity; ephemeral stays isolated."""
    tok = _make_byte_tokenizer(tmp_path)
    target_text = "def merge_sorted_chunks(left, right):\n    out = []\n    return out\n"
    target_ids = list(tok.encode(target_text, add_special_tokens=False))

    def _make_oracle_model() -> _ScriptedQwenModel:
        state = {"prefix_len": None}

        def _pred(hist: list[int], prev_off: int, s: int, pos: int) -> int:
            if prev_off == 0 and pos == s - 1:
                state["prefix_len"] = len(hist)
            if state["prefix_len"] is None:
                return tok.eos_token_id
            gen_idx = len(hist) - int(state["prefix_len"])
            if 0 <= gen_idx < len(target_ids):
                return target_ids[gen_idx]
            return tok.eos_token_id

        m = _ScriptedQwenModel(tok.vocab_size, _pred, hidden_size=2560, is_moe=False)
        m._state = state  # type: ignore[attr-defined]
        return m

    def _run_fresh(prompt: str, *, eng: FastQwen3Engine, **kw: Any) -> Any:
        eng.model._state["prefix_len"] = None  # type: ignore[attr-defined]
        eng.model.forward_calls = 0
        return eng.generate_batch([prompt], max_tokens=96, temperature=0.0, **kw)

    m_base = _make_oracle_model()
    eng = FastQwen3Engine(model=m_base, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0)
    try:
        # Baseline Turn 2 (speculative=False) on a short prompt WITHOUT the function body in prompt
        short_prompt = "Emit the cached helper function."
        res_van = _run_fresh(short_prompt, eng=eng, speculative=False)
        van_ids = res_van.items[0].token_ids
        van_fwd = m_base.forward_calls
        assert van_ids == target_ids

        # Turn 1 under session_id="code-1" produces `target_ids` and commits the tail into SessionSuffixTree
        res_t1 = _run_fresh("First draft of helper.", eng=eng, session_id="code-1", speculative=True)
        assert res_t1.items[0].token_ids == van_ids
        assert _sha_tokens(res_t1.items[0].token_ids) == _sha_tokens(van_ids)

        # Turn 2 under the SAME session_id="code-1" hits the cross-turn suffix buffer -> huge forward_calls reduction!
        res_t2 = _run_fresh(short_prompt, eng=eng, session_id="code-1", speculative=True)
        t2_fwd = m_base.forward_calls
        assert res_t2.items[0].token_ids == van_ids
        assert _sha_tokens(res_t2.items[0].token_ids) == _sha_tokens(van_ids)
        spec_stats = res_t2.stats
        assert spec_stats["speculative_backend"] == "session_suffix_linear"
        assert spec_stats["total_draft_accepted"] >= 20
        assert spec_stats["suffix_memory_bytes"] <= 4 * 1024 * 1024
        assert t2_fwd * 2 < van_fwd, f"Expected >=2x fewer forwards on Turn 2, got {t2_fwd} vs {van_fwd}"

        # Ephemeral call (no session_id / no session_drafter) MUST NOT reuse Turn 1 tokens from "code-1"
        res_eph = _run_fresh(short_prompt, eng=eng, speculative=True)
        assert res_eph.items[0].token_ids == van_ids
        assert res_eph.stats["total_draft_accepted"] < spec_stats["total_draft_accepted"] // 4
        assert eng._ephemeral_suffix_drafter is not None
        assert eng._ephemeral_suffix_drafter.total_tokens_streamed <= res_eph.items[0].prompt_tokens + len(van_ids) + 4
    finally:
        eng.close()


def test_engine_cold_prose_adaptive_k0_fallback_parity(tmp_path: Path) -> None:
    """With an unrelated distractor session corpus, cold non-repetitive prose falls back cleanly to `K=0`."""
    tok = _make_byte_tokenizer(tmp_path)
    cold_prose = "An elderly astronomer polished her brass sextant beneath crisp November clouds."
    cold_ids = list(tok.encode(cold_prose, add_special_tokens=False))
    distractor = "SELECT user_id, latency_ms FROM metrics_v4 WHERE region = 'us-west-2' LIMIT 64;\n" * 6

    state = {"prefix_len": None}

    def _pred(hist: list[int], prev_off: int, s: int, pos: int) -> int:
        if prev_off == 0 and pos == s - 1:
            state["prefix_len"] = len(hist)
        if state["prefix_len"] is None:
            return tok.eos_token_id
        gi = len(hist) - int(state["prefix_len"])
        return cold_ids[gi] if 0 <= gi < len(cold_ids) else tok.eos_token_id

    model = _ScriptedQwenModel(tok.vocab_size, _pred, hidden_size=2560, is_moe=False)
    eng = FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0)
    try:
        drafter = SessionSuffixTree(adaptive_gate=True)
        drafter.add_session_tokens(tok.encode(distractor, add_special_tokens=False))

        state["prefix_len"] = None
        r_off = eng.generate_batch(["Write a single original sentence."], max_tokens=96, temperature=0.0, speculative=False)
        state["prefix_len"] = None
        r_on = eng.generate_batch(
            ["Write a single original sentence."],
            max_tokens=96,
            temperature=0.0,
            speculative=True,
            session_drafter=drafter,
        )
        assert r_on.items[0].token_ids == r_off.items[0].token_ids
        st = r_on.stats
        assert st["speculative_backend"] == "session_suffix_linear"
        assert st["k0_steps"] >= len(cold_ids) // 2
    finally:
        eng.close()


def test_engine_json_grammar_exact_and_opt_in_allow_ff_jump(tmp_path: Path) -> None:
    """Test real `llguidance` JSON grammar under both default exact mode (`allow_ff_jump=False`) and `allow_ff_jump=True`."""
    tok = _make_byte_tokenizer(tmp_path)
    schema = {
        "type": "object",
        "properties": {
            "service_name": {"type": "string", "minLength": 4, "maxLength": 16},
            "status_code": {"type": "integer", "enum": [200, 503]},
            "remediation_note": {"type": "string", "minLength": 4, "maxLength": 20},
        },
        "required": ["service_name", "status_code", "remediation_note"],
        "additionalProperties": False,
    }
    target_json = '{"service_name":"billing","status_code":503,"remediation_note":"scale_up"}'
    # Build deterministic byte predictor that follows `target_json` matching each generated prefix.
    target_bytes = list(tok.encode(target_json, add_special_tokens=False))
    # Map every prefix of `target_json` (suffix of history) -> next token!
    prefix_next: dict[tuple[int, ...], int] = {}
    for idx in range(len(target_bytes) - 1):
        prefix_next[tuple(target_bytes[: idx + 1])] = target_bytes[idx + 1]

    def _pred(hist: list[int], _prev_off: int, _s: int, _pos: int) -> int:
        for plen in range(min(len(hist), len(target_bytes) - 1), 0, -1):
            key = tuple(hist[-plen:])
            if key in prefix_next:
                return prefix_next[key]
        return tok.eos_token_id

    model = _ScriptedQwenModel(tok.vocab_size, _pred, hidden_size=2560, is_moe=False)
    eng = FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0)
    try:
        prompt = 'Record: "billing" returned 503 so "scale_up" immediately.'
        r_off = eng.generate_batch(
            [prompt],
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=128,
            temperature=0.0,
            speculative=False,
        )
        assert r_off.items[0].valid_schema is True
        assert r_off.items[0].parsed == {
            "service_name": "billing",
            "status_code": 503,
            "remediation_note": "scale_up",
        }

        # Default exact mode (`allow_ff_jump=False`): 100% SHA-256 bit-exact parity, `ff_jump_steps == 0`
        model.keep_from_col_calls.clear()
        r_exact = eng.generate_batch(
            [prompt],
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=128,
            temperature=0.0,
            speculative=True,
            allow_ff_jump=False,
        )
        assert r_exact.items[0].valid_schema is True
        assert r_exact.items[0].token_ids == r_off.items[0].token_ids
        assert r_exact.items[0].parsed == r_off.items[0].parsed
        assert r_exact.stats.get("ff_jump_steps", 0) == 0
        # Exact mode chunks spans to <= 8 (`keep_from_col` slice stays inside exact_verify_context <= 8)
        assert all(seq_len <= 8 for seq_len, _kfc in model.keep_from_col_calls)

        # Opt-in FF-jump mode (`allow_ff_jump=True`): single-pass native FF jump across arbitrary-length FF span!
        model.keep_from_col_calls.clear()
        r_ff = eng.generate_batch(
            [prompt],
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=128,
            temperature=0.0,
            speculative=True,
            allow_ff_jump=True,
        )
        assert r_ff.items[0].valid_schema is True
        assert r_ff.items[0].parsed == r_off.items[0].parsed
        assert r_ff.items[0].token_ids == r_off.items[0].token_ids
        assert r_ff.stats.get("ff_jump_steps", 0) >= 1
        assert r_ff.stats.get("ff_jump_tokens", 0) >= 1
        assert len(model.keep_from_col_calls) >= 1
        assert all(kfc == seq_len - 1 for seq_len, kfc in model.keep_from_col_calls)
        assert any(seq_len > 8 for seq_len, _kfc in model.keep_from_col_calls)
    finally:
        eng.close()


def test_engine_mtp_circuit_breaker_falls_back_to_session_suffix_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When native MTP circuit-breaker trips in auto mode, `_decode_single` falls back to `SessionSuffixTree` with 100% parity."""
    tok = _make_byte_tokenizer(tmp_path)
    small_cfg = _make_hybrid_cfg(vocab_size=tok.vocab_size, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    w = _make_synthetic_weights(small_cfg, seed=91, include_mtp=True)
    model = FastQwen3Model(small_cfg, w)
    drafter = Qwen3MtpDrafter(small_cfg, w, norm_add_one=False)

    def _fast_cb(**_kw: Any) -> Any:
        from fast_shared.mtp_breaker import MtpCircuitBreaker, MtpCircuitBreakerConfig

        # Trip immediately after 1 low-accept verify call (committed < 3.9 tokens/round)
        return MtpCircuitBreaker(
            MtpCircuitBreakerConfig(
                min_rounds=1,
                window_size=1,
                min_tokens_per_round=3.9,
                max_zero_accept_streak=1,
            )
        )

    drafter.make_circuit_breaker = _fast_cb  # type: ignore[method-assign]
    real_should = q3_engine_mod.should_use_speculative_qwen
    monkeypatch.setattr(
        q3_engine_mod,
        "should_use_speculative_qwen",
        lambda b, temp, **kw: real_should(b, temp, **{**kw, "hidden_size": 4096}),
    )

    eng = FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=drafter, warmup=False, prefix_cache_mb=0)
    try:
        prompt = "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta"
        r_off = eng.generate_batch([prompt], max_tokens=20, temperature=0.0, speculative=False)
        r_auto = eng.generate_batch([prompt], max_tokens=20, temperature=0.0, speculative=None, session_id="mtp-fb")
        assert r_auto.items[0].token_ids == r_off.items[0].token_ids
        st = r_auto.stats
        assert st["speculative_backend"] == "session_suffix_linear_fallback"
        assert "mtp-fb" in eng._session_drafters
    finally:
        eng.close()


def test_engine_strict_bypass_for_b_gt_1_moe_temp_gt_0_and_spec_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm `B > 1`, `is_moe=True`, `temperature > 0`, and `speculative=False` NEVER enter `SessionSuffixTree`."""
    tok = _make_byte_tokenizer(tmp_path)
    calls = {"draft_tree": 0}
    orig_dt = SessionSuffixTree.draft_tree

    def _spy_dt(self: SessionSuffixTree, *a: Any, **kw: Any) -> Any:
        calls["draft_tree"] += 1
        return orig_dt(self, *a, **kw)

    monkeypatch.setattr(SessionSuffixTree, "draft_tree", _spy_dt)

    # 1. Dense model: B > 1, temperature > 0, speculative=False must never invoke draft_tree
    cfg_d = _make_hybrid_cfg(vocab_size=tok.vocab_size, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    m_d = FastQwen3Model(cfg_d, _make_synthetic_weights(cfg_d, seed=31))
    eng_d = FastQwen3Engine(model=m_d, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0)
    try:
        _ = eng_d.generate_batch(["repeat repeat repeat", "repeat repeat repeat"], max_tokens=8, temperature=0.0, speculative=True, session_id="b2")
        assert calls["draft_tree"] == 0

        _ = eng_d.generate_batch(["repeat repeat repeat"], max_tokens=8, temperature=0.7, speculative=True, session_id="t07")
        assert calls["draft_tree"] == 0

        r_off = eng_d.generate_batch(["repeat repeat repeat"], max_tokens=8, temperature=0.0, speculative=False, session_id="off")
        assert calls["draft_tree"] == 0
        assert r_off.stats.get("speculative_backend") is None
    finally:
        eng_d.close()

    # 2. MoE model (`is_moe=True`): strictly bypassed even at B == 1 with speculative=True & session_id
    cfg_m = _make_hybrid_cfg(vocab_size=tok.vocab_size, hidden_size=128, intermediate_size=256, head_dim=64, tie=True, is_moe=True)
    m_m = FastQwen3Model(cfg_m, _make_synthetic_weights(cfg_m, seed=41))
    eng_m = FastQwen3Engine(model=m_m, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0)
    try:
        r_moe = eng_m.generate_batch(["repeat repeat repeat"], max_tokens=8, temperature=0.0, speculative=True, session_id="moe")
        assert calls["draft_tree"] == 0
        assert r_moe.stats.get("speculative_backend") is None
    finally:
        eng_m.close()


def test_engine_b1_speculative_grammar_zero_clone_verify_and_suffix_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `FastQwen3Engine` B=1 speculative JSON decode uses zero `LLMatcher.deep_copy()` calls."""
    from fast_shared.grammar import GrammarHelper

    tok = _make_byte_tokenizer(tmp_path)
    schema = {
        "type": "object",
        "properties": {
            "service_name": {"type": "string", "minLength": 3, "maxLength": 20},
            "status_code": {"type": "integer", "enum": [200, 503]},
            "remediation_note": {"type": "string", "minLength": 4, "maxLength": 20},
        },
        "required": ["service_name", "status_code", "remediation_note"],
        "additionalProperties": False,
    }
    target_json = '{"service_name":"billing","status_code":503,"remediation_note":"scale_up"}'
    target_bytes = list(tok.encode(target_json, add_special_tokens=False))
    prefix_next: dict[tuple[int, ...], int] = {}
    for idx in range(len(target_bytes) - 1):
        prefix_next[tuple(target_bytes[: idx + 1])] = target_bytes[idx + 1]

    def _pred(hist: list[int], _prev_off: int, _s: int, _pos: int) -> int:
        for plen in range(min(len(hist), len(target_bytes) - 1), 0, -1):
            key = tuple(hist[-plen:])
            if key in prefix_next:
                return prefix_next[key]
        return tok.eos_token_id

    class _SpyMatcher:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.deep_copy_calls = 0
            self.rollback_calls = 0

        def validate_tokens(self, tokens: list[int]) -> Any:
            return self._inner.validate_tokens(tokens)

        def try_consume_tokens(self, tokens: list[int]) -> int:
            return int(self._inner.try_consume_tokens(tokens))

        def consume_token(self, tok_id: int) -> bool:
            return bool(self._inner.consume_token(tok_id))

        def consume_tokens(self, tokens: list[int]) -> bool:
            return bool(self._inner.consume_tokens(tokens))

        def rollback(self, count: int) -> Any:
            self.rollback_calls += 1
            return self._inner.rollback(count)

        def compute_ff_tokens(self) -> list[int]:
            return [int(t) for t in self._inner.compute_ff_tokens()]

        def is_stopped(self) -> bool:
            return bool(self._inner.is_stopped())

        def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
            self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

        def deep_copy(self) -> Any:
            self.deep_copy_calls += 1
            return _SpyMatcher(self._inner.deep_copy())

    spies: list[_SpyMatcher] = []
    orig_new_matcher = GrammarHelper.new_matcher

    def _spy_new_matcher(self: GrammarHelper) -> _SpyMatcher:
        m = _SpyMatcher(orig_new_matcher(self))
        spies.append(m)
        return m

    monkeypatch.setattr(GrammarHelper, "new_matcher", _spy_new_matcher)

    model = _ScriptedQwenModel(tok.vocab_size, _pred, hidden_size=2560, is_moe=False)
    eng = FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0)
    try:
        # Seed session with an overlapping + partially-mismatched prior JSON turn to exercise both
        # accepted drafts and partial rejection rollbacks inside `verify_draft_sequence_b1`.
        prior_turn = '{"service_name":"billing","status_code":200,"remediation_note":"scale_down"}'
        prompt = f'Prior: {prior_turn}\nNow emit billing 503 scale_up.'
        r_off = eng.generate_batch(
            [prompt],
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=128,
            temperature=0.0,
            speculative=False,
        )
        spies.clear()
        r_zc = eng.generate_batch(
            [prompt],
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=128,
            temperature=0.0,
            speculative=True,
            session_id="zc-q3",
        )
        assert r_zc.items[0].valid_schema is True
        assert r_zc.items[0].token_ids == r_off.items[0].token_ids
        assert r_zc.items[0].parsed == r_off.items[0].parsed
        assert r_zc.stats.get("spec_verify_calls", 0) >= 1
        assert len(spies) >= 1
        assert sum(s.deep_copy_calls for s in spies) == 0
        assert sum(s.rollback_calls for s in spies) >= 1

        # Rollback-only matcher (NO `deep_copy` attribute) must ALSO succeed via zero-clone capability guards!
        class _RollbackOnlyMatcher:
            def __init__(self, inner: Any) -> None:
                self._base = inner
                self.rollback_calls = 0

            def validate_tokens(self, tokens: list[int]) -> Any:
                return self._base.validate_tokens(tokens)

            def try_consume_tokens(self, tokens: list[int]) -> int:
                return int(self._base.try_consume_tokens(tokens))

            def consume_token(self, tok_id: int) -> bool:
                return bool(self._base.consume_token(tok_id))

            def consume_tokens(self, tokens: list[int]) -> bool:
                return bool(self._base.consume_tokens(tokens))

            def rollback(self, count: int) -> Any:
                self.rollback_calls += 1
                return self._base.rollback(count)

            def compute_ff_tokens(self) -> list[int]:
                return [int(t) for t in self._base.compute_ff_tokens()]

            def is_stopped(self) -> bool:
                return bool(self._base.is_stopped())

            def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
                self._base.unsafe_compute_mask_ptr(ptr, nbytes)

        rb_only_spies: list[_RollbackOnlyMatcher] = []

        def _rb_only_new_matcher(self: GrammarHelper) -> _RollbackOnlyMatcher:
            m = _RollbackOnlyMatcher(orig_new_matcher(self))
            rb_only_spies.append(m)
            return m

        monkeypatch.setattr(GrammarHelper, "new_matcher", _rb_only_new_matcher)
        r_rb = eng.generate_batch(
            [prompt],
            json_schema=schema,
            whitespace_flexible=False,
            max_tokens=128,
            temperature=0.0,
            speculative=True,
            session_id="zc-q3-rbonly",
        )
        assert r_rb.items[0].valid_schema is True
        assert r_rb.items[0].token_ids == r_off.items[0].token_ids
        assert r_rb.stats.get("spec_verify_calls", 0) >= 1
        assert len(rb_only_spies) >= 1 and sum(s.rollback_calls for s in rb_only_spies) >= 1
    finally:
        eng.close()


def test_b1_dense_k0_steps_preserve_exact_gdn_order_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm `B=1` dense speculative `k0` (`T=1`) steps pass `exact_order=True` while `speculative=False` keeps `None`."""
    tok = _make_byte_tokenizer(tmp_path)
    cfg = _make_hybrid_cfg(vocab_size=tok.vocab_size, hidden_size=128, intermediate_size=256, head_dim=64, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_weights(cfg, seed=53))
    eng = FastQwen3Engine(model=model, tokenizer=tok, mtp_drafter=None, warmup=False, prefix_cache_mb=0)
    seen_t1_exact: list[bool | None] = []
    orig_fh = model.forward_hidden

    def _spy_fh(tokens: mx.array, cache: Any, *args: Any, **kwargs: Any) -> mx.array:
        if int(tokens.shape[1]) == 1:
            seen_t1_exact.append(kwargs.get("exact_order", None))
        return orig_fh(tokens, cache, *args, **kwargs)

    monkeypatch.setattr(model, "forward_hidden", _spy_fh)
    try:
        # 1. Speculative=False: T=1 decode must preserve exact_order=None (fs-viwu min_t=2 M4 Pro throughput)
        _ = eng.generate_batch(["abcdefghij"], max_tokens=5, temperature=0.0, speculative=False)
        assert seen_t1_exact and all(v is None for v in seen_t1_exact)

        # 2. Speculative=True with cold non-repeating prompt (k0 steps): T=1 steps must pass exact_order=True
        #    so MLX 0.32.4 M4 Pro never mixes BF16-g mx.fast.gated_delta_update with FP32-g verify steps.
        seen_t1_exact.clear()
        _ = eng.generate_batch(
            ["qwertyuiopasdfghjklzxcvbnm"],
            max_tokens=6,
            temperature=0.0,
            speculative=True,
            session_drafter=SessionSuffixTree(adaptive_gate=True),
        )
        assert seen_t1_exact and all(v is True for v in seen_t1_exact)
    finally:
        eng.close()
