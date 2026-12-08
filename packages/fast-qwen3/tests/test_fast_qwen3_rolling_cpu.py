"""Pure-synthetic CPU/GPU parity tests for `fast_qwen3.rolling` continuous-batching slot decoder."""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from fast_qwen3 import FastQwen3Engine, FastQwen3Model, FastQwen3Tokenizer, Qwen3Config
from fast_qwen3.rolling import (
    RollingDeltaSlotCache,
    RollingHybridCache,
    RollingKVCache,
    forward_hidden_rolling,
    run_qwen3_decode_rolling,
)


def _make_tiny_byte_tokenizer(tmp_path: Path) -> FastQwen3Tokenizer:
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


def _small_dense_cfg(vocab_size: int = 320, *, tie: bool = True) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=vocab_size,
        tie_word_embeddings=tie,
        full_attention_interval=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        mtp_num_hidden_layers=0,
    )


def _make_synthetic_qwen3_weights(cfg: Qwen3Config, *, seed: int = 11) -> dict[str, mx.array]:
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
        return (mx.full((dim,), 1.0, dtype=mx.float32) + mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16)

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
            w[f"{gpx}.conv1d.weight"] = (
                mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05
            ).astype(mx.bfloat16)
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
        mpx = f"{px}.mlp"
        w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.down_proj.weight"] = r_w(h, inter)

    mx.eval(*w.values())
    return w


def test_rolling_kv_cache_scatter_and_zero_cross_slot_leakage() -> None:
    """Verify `(B_slots, Cap, n_kv, hd)` in-place scatter, single-doc attend, and BF16-masked decode isolation."""
    b_slots, cap, n_q, n_kv, hd = 4, 16, 4, 2, 32
    kv = RollingKVCache(b_slots=b_slots, cap=cap, n_kv=n_kv, head_dim=hd)
    assert kv.k_buf.shape == (b_slots, cap, n_kv, hd)
    assert kv.v_buf.shape == (b_slots, cap, n_kv, hd)
    assert kv.k_buf.dtype == mx.bfloat16

    mx.random.seed(5)
    # Slot 0 has 3 valid tokens; Slot 2 has 5 valid tokens; Slot 1 & 3 are poisoned with huge sentinel values
    kv.k_buf[1, :] = mx.full((cap, n_kv, hd), 1e4, dtype=mx.bfloat16)
    kv.v_buf[1, :] = mx.full((cap, n_kv, hd), 1e4, dtype=mx.bfloat16)
    # Also poison unused tail positions of Slot 0 (pos 3..cap-1) to prove valid_lens masking prevents leakage!
    kv.k_buf[0, 3:] = mx.full((cap - 3, n_kv, hd), -1e4, dtype=mx.bfloat16)
    kv.v_buf[0, 3:] = mx.full((cap - 3, n_kv, hd), -1e4, dtype=mx.bfloat16)

    k0 = mx.random.normal((1, n_kv, 3, hd)).astype(mx.bfloat16)
    v0 = mx.random.normal((1, n_kv, 3, hd)).astype(mx.bfloat16)
    k2 = mx.random.normal((1, n_kv, 5, hd)).astype(mx.bfloat16)
    v2 = mx.random.normal((1, n_kv, 5, hd)).astype(mx.bfloat16)
    kv.scatter_prefill(0, k0, v0, start_pos=0)
    kv.scatter_prefill(2, k2, v2, start_pos=0)

    # Decode step writing pos=3 for slot 0 and pos=5 for slot 2
    k_step = mx.random.normal((2, n_kv, 1, hd)).astype(mx.bfloat16)
    v_step = mx.random.normal((2, n_kv, 1, hd)).astype(mx.bfloat16)
    kv.scatter_decode_step([0, 2], [3, 5], k_step, v_step)

    q_dec = mx.random.normal((2, n_q, 1, hd)).astype(mx.bfloat16)
    scale = hd**-0.5
    out_rolling = kv.attend_rolling_decode(q_dec, [0, 2], [4, 6], scale)

    # Reference single-slot SDPA on exact [0..4) and [0..6) without any neighbor or tail poison
    ref_0 = kv.attend_slot_single(0, q_dec[0:1], 4, scale)
    ref_2 = kv.attend_slot_single(2, q_dec[1:2], 6, scale)
    mx.eval(out_rolling, ref_0, ref_2)

    assert not bool(mx.any(mx.isnan(out_rolling)).item())
    diff0 = float(mx.max(mx.abs(out_rolling[0:1].astype(mx.float32) - ref_0.astype(mx.float32))).item())
    diff2 = float(mx.max(mx.abs(out_rolling[1:2].astype(mx.float32) - ref_2.astype(mx.float32))).item())
    assert diff0 < 2e-2
    assert diff2 < 2e-2
    # Slot 1 poison must be completely untouched
    assert float(mx.min(kv.k_buf[1]).item()) > 9000.0


def test_rolling_delta_slot_cache_int8_and_fp32_isolation() -> None:
    """Verify `RollingDeltaSlotCache` slice/scatter/reset isolation in `int8_blk32`, `int8_ef4`, and `fp32`."""
    b_slots, conv_k, d_conv, hv, dv, dk = 4, 4, 16, 4, 32, 32
    for mode in ("int8_blk32", "int8_ef4", "fp32"):
        rc = RollingDeltaSlotCache(
            b_slots,
            conv_k,
            d_conv,
            hv,
            dv,
            dk,
            gdn_state_mode=mode,
        )
        assert rc.state_mode == mode
        assert (rc.rec_ef is not None) == (mode == "int8_ef4")
        sub = rc.slice_for_slots([1, 3])
        assert sub.state_mode == mode
        assert sub.conv_state is not None and sub.conv_state.shape == (2, conv_k - 1, d_conv)

        mx.random.seed(9)
        sub.conv_state = mx.random.normal((2, conv_k - 1, d_conv)).astype(mx.bfloat16)
        sub.rec_state = mx.random.normal((2, hv, dv, dk)).astype(mx.float32) * 0.5
        rc.scatter_from_subcache([1, 3], sub)

        # Slots 0 and 2 must remain strictly zero
        sub_unused = rc.slice_for_slots([0, 2])
        mx.eval(sub_unused.conv_state, sub_unused.rec_state)
        assert float(mx.max(mx.abs(sub_unused.conv_state.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(sub_unused.rec_state.astype(mx.float32))).item()) == 0.0

        # Active slots 1 and 3 retain exact scattered values
        sub_check = rc.slice_for_slots([1, 3])
        mx.eval(sub_check.conv_state, sub_check.rec_state, sub.conv_state, sub.rec_state)
        assert float(mx.max(mx.abs(sub_check.conv_state.astype(mx.float32) - sub.conv_state.astype(mx.float32))).item()) == 0.0
        tol = {"int8_blk32": 2e-2, "int8_ef4": 1.5e-3, "fp32": 0.0}[mode]
        assert float(mx.max(mx.abs(sub_check.rec_state.astype(mx.float32) - sub.rec_state.astype(mx.float32))).item()) <= tol

        # Resetting slot 1 leaves slot 3 intact
        rc.reset_slots([1])
        s1 = rc.slice_for_slots([1])
        s3 = rc.slice_for_slots([3])
        mx.eval(s1.conv_state, s1.rec_state, s3.conv_state, s3.rec_state)
        assert float(mx.max(mx.abs(s1.rec_state.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(s3.rec_state.astype(mx.float32))).item()) > 0.0


def test_rolling_int8_ef4_layer0_fp32_matches_b1_cache() -> None:
    """Rolling `int8_ef4` slots keep layer 0 fp32 and track the `B=1` `int8_ef4` cache through prefill and decode."""
    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=11), enable_fusion=True)
    rc = RollingHybridCache(model, b_slots=3, cap=32, gdn_state_mode="int8_ef4")
    gdn = [e for e in rc.layer_caches if isinstance(e, RollingDeltaSlotCache)]
    assert [e.state_mode for e in gdn] == ["fp32", "int8_ef4", "int8_ef4"]
    assert gdn[0].rec_ef is None and all(e.rec_ef is not None for e in gdn[1:])
    assert all(any(a is e.rec_ef for a in rc.state_arrays()) for e in gdn[1:])

    p = [10, 20, 30, 40, 50]
    c_b1 = model.make_cache(gdn_state_mode="int8_ef4")
    h_pf_b1 = model.forward_hidden(mx.array([p], dtype=mx.int32), c_b1)
    h_s1_b1 = model.forward_hidden(mx.array([[61]], dtype=mx.int32), c_b1)
    h_pf_rc = rc.prefill_slots([2], [p])
    h_s1_rc = forward_hidden_rolling(model, rc, mx.array([[61]], dtype=mx.int32), [2], [5], [6])
    mx.eval(h_pf_b1, h_s1_b1, h_pf_rc, h_s1_rc)
    # Same bounds as the fp32 rolling check: the slot kernel and the B=1 kernel share the state math.
    _assert_within_bf16_steps(h_pf_rc[0], h_pf_b1[0, -1], max_steps=2.0, label="int8_ef4 prefill hidden")
    _assert_within_bf16_steps(h_s1_rc[0, 0], h_s1_b1[0, 0], max_steps=16.0, label="int8_ef4 decode-step hidden")
    # Untouched slots stay exactly zero in every pool, residual included.
    for e in gdn[1:]:
        assert e.rec_ef is not None and not bool(mx.any(e.rec_ef[:2]).item())
        assert bool(mx.any(e.rec_ef[2]).item())


def _bf16_step(x: float) -> float:
    """Spacing of bf16 values at magnitude `|x|` (8 significant bits)."""
    ax = abs(float(x))
    return 2.0 ** (math.floor(math.log2(ax)) - 7) if ax > 0.0 else 2.0**-133


# Rolling and B=1 decode round differently (int8 vs fp32 GDN state, fused vs unfused kernels). On this random toy
# model one free-text row reaches an exact or one-step tie between its top two logits (prompt 4, token 31: 85 vs 107
# at 1.367, measured on Base M5 and M4 Pro 2026-11-28), and which side a path lands on depends on chip and state
# precision. So an unconstrained row may diverge once, only at such a tie of the B=1 fp32-state reference.
_NEAR_TIE_MAX_BF16_STEPS = 2.0


def _assert_parity_or_near_tie(
    model: FastQwen3Model,
    prompt_ids: list[int],
    ref_ids: list[int],
    got_ids: list[int],
    *,
    constrained: bool,
    label: str,
) -> bool:
    """Exact token parity, or (unconstrained rows only) one divergence at a reference near tie; True if exact."""
    if got_ids == ref_ids:
        return True
    k = next(i for i in range(min(len(ref_ids), len(got_ids)) + 1) if i == min(len(ref_ids), len(got_ids)) or ref_ids[i] != got_ids[i])
    detail = f"{label}: diverged at token {k}\n  got={got_ids}\n  ref={ref_ids}"
    assert not constrained, f"{detail}\n  grammar-constrained rows must match exactly"
    assert k < len(ref_ids) and k < len(got_ids), f"{detail}\n  one sequence ended early"
    seq = list(prompt_ids) + list(ref_ids[:k])
    cache = model.make_cache(kv_step=max(256, len(seq) + 8), gdn_state_mode="fp32", batch_size=1)
    h = model.forward_hidden(mx.array([seq], dtype=mx.int32), cache)
    logits = np.array(model.project_logits(h[:, -1:, :])[0, 0].astype(mx.float32))
    a, b = int(ref_ids[k]), int(got_ids[k])
    top2 = {int(t) for t in np.argsort(-logits, kind="stable")[:2]}
    assert {a, b} == top2, f"{detail}\n  tokens {a}, {b} are not the reference's top two {sorted(top2)}"
    steps = abs(float(logits[a]) - float(logits[b])) / _bf16_step(max(abs(float(logits[a])), abs(float(logits[b]))))
    assert steps <= _NEAR_TIE_MAX_BF16_STEPS, f"{detail}\n  top-two gap {steps:.1f} bf16 steps > {_NEAR_TIE_MAX_BF16_STEPS}"
    return False


def _assert_within_bf16_steps(got: mx.array, ref: mx.array, *, max_steps: float, label: str) -> None:
    """Element-wise |got - ref| within `max_steps` bf16 steps at max(|got|, |ref|, 1.0) (near-zero elements carry
    the absolute error of their O(1) inputs, so their own spacing would overstate it)."""
    g = np.array(got.astype(mx.float32))
    r = np.array(ref.astype(mx.float32))
    mag = np.maximum(np.maximum(np.abs(g), np.abs(r)), 1.0)
    steps = np.abs(g - r) / np.exp2(np.floor(np.log2(mag)) - 7)
    i = int(np.argmax(steps))
    assert steps[i] <= max_steps, f"{label}: element {i} differs by {steps[i]:.1f} bf16 steps (got {g[i]}, ref {r[i]}) > {max_steps}"


def test_rolling_decode_12_mixed_prompts_exact_b1_parity(tmp_path: Path) -> None:
    """Verify `run_qwen3_decode_rolling` across 12 mixed prompts (`B_slots=4`, `int8_blk32`, `upfront_ff`, mixed schemas) matches `B=1` token-for-token, except one free-text divergence allowed at a reference near tie."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=11)
    model = FastQwen3Model(cfg, w, enable_fusion=True)
    eng = FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=0,
        max_prefix_cache_entries=0,
    )
    try:
        # Schema A has a long deterministic upfront_ff prefix; Schema B has a different object schema; None is free-text
        schema_a = {
            "type": "object",
            "properties": {
                "record_classification_kind": {"type": "string", "enum": ["bill", "notice"]},
                "verified_status": {"type": "boolean"},
            },
            "required": ["record_classification_kind", "verified_status"],
            "additionalProperties": False,
        }
        schema_b = {
            "type": "object",
            "properties": {
                "count": {"type": "integer", "enum": [1, 2, 3]},
                "note": {"type": "string", "enum": ["ok", "skip"]},
            },
            "required": ["count", "note"],
            "additionalProperties": False,
        }
        schema_const = {
            "type": "object",
            "properties": {"fixed": {"type": "boolean", "const": True}},
            "required": ["fixed"],
            "additionalProperties": False,
        }

        prompts = [
            "Short A1",
            "Medium prompt B2 with extra tokens for uneven length distribution.",
            "Long C3 " + ("alpha beta gamma delta " * 14),
            "Tiny D4",
            "Free text E5 summary request.",
            "Schema const F6",
            "Medium G7 record header: invoice 777 regional warehouse audit.",
            "Long H8 " + ("statutory compliance filing payload " * 11),
            "Short I9",
            "Medium J10 classification item with trailing details.",
            "Free text K11 another unconstrained sequence.",
            "Long L12 " + ("procurement reconciliation item " * 13),
        ]
        per_schemas = [
            schema_a,
            schema_b,
            schema_a,
            schema_b,
            None,
            schema_const,
            schema_a,
            schema_b,
            schema_a,
            schema_b,
            None,
            schema_a,
        ]
        assert len(prompts) == 12

        # Sequential B=1 ground truth via FastQwen3Engine.generate(...)
        b1_items = [
            eng.generate(
                p,
                json_schema=sch,
                max_tokens=36,
                temperature=0.0,
                speculative=False,
            )
            for p, sch in zip(prompts, per_schemas)
        ]

        # Rolling continuous-batching decode (`B_slots=4`, multiple refills, `int8_blk32` GDN, `upfront_ff` folding)
        encoded = [eng.tokenizer.encode_chat(p) for p in prompts]
        grammars = [eng._get_grammar_helper(sch, None) if sch is not None else None for sch in per_schemas]
        schema_objs = [g.schema_obj if g is not None else None for g in grammars]
        assert grammars[0] is not None and len(grammars[0].upfront_ff) >= 4

        rolling_items, roll_stats = run_qwen3_decode_rolling(
            model,
            eng.tokenizer,
            encoded,
            grammars,
            schema_objs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=4,
            Cap=600,
            max_tokens=36,
            temperature=0.0,
            gdn_state_mode="int8_blk32",
            prefill_chunk_size=64,
        )

        assert len(rolling_items) == 12
        assert roll_stats["b_slots"] == 4
        assert roll_stats["gdn_state_mode"] == "int8_blk32"
        assert roll_stats["refills"] >= 2
        assert roll_stats["ff_tokens"] > 0

        for idx, (ref, got) in enumerate(zip(b1_items, rolling_items)):
            if _assert_parity_or_near_tie(
                model, encoded[idx], ref.token_ids, got.token_ids, constrained=per_schemas[idx] is not None, label=f"Prompt {idx}"
            ):
                assert got.text == ref.text
                assert got.finish_reason == ref.finish_reason
                assert got.valid_schema == ref.valid_schema
                assert got.parsed == ref.parsed

        # Also verify fp32 GDN mode + auto Cap=None + single-step forward_hidden_rolling parity
        rolling_fp32, stats_fp32 = run_qwen3_decode_rolling(
            model,
            eng.tokenizer,
            encoded[:5],
            grammars[:5],
            schema_objs[:5],
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=None,
            max_tokens=36,
            temperature=0.0,
            gdn_state_mode="fp32",
            prefill_chunk_size=64,
        )
        assert stats_fp32["cap"] >= max(len(e) for e in encoded[:5]) + 36
        for idx in range(5):
            _assert_parity_or_near_tie(
                model, encoded[idx], b1_items[idx].token_ids, rolling_fp32[idx].token_ids,
                constrained=per_schemas[idx] is not None, label=f"fp32 rolling prompt {idx}",
            )

        # Verify prefix_restore_fn + RollingHybridCache.restore_slot_from_hybrid_cache parity
        from fast_qwen3 import split_lcp_ids

        shared_pfx = "Shared prefix context block " * 8
        pfx_prompts = [shared_pfx + "Alpha", shared_pfx + "Beta extra words"]
        pfx_enc = [eng.tokenizer.encode_chat(p) for p in pfx_prompts]
        pfx_ids, _ = split_lcp_ids(pfx_enc, min_lcp=32)
        assert len(pfx_ids) >= 32
        c_pfx = model.make_cache(kv_step=256)
        _ = model.forward_hidden(mx.array([pfx_ids], dtype=mx.int32), c_pfx)
        mx.eval(
            *[x for c in c_pfx if hasattr(c, "conv_state") for x in (c.conv_state, c.rec_state)]
            + [x for c in c_pfx if hasattr(c, "keys") for x in (c.keys, c.values)]
        )
        pfx_refs = [
            eng.generate(p, json_schema=schema_a, max_tokens=36, temperature=0.0, speculative=False)
            for p in pfx_prompts
        ]
        pfx_grams = [eng._get_grammar_helper(schema_a, None)] * 2
        pfx_schs = [pfx_grams[0].schema_obj] * 2

        def _restore_pfx(full_ids, rcache: RollingHybridCache, slot_id: int) -> int:
            if len(full_ids) > len(pfx_ids) and list(full_ids[: len(pfx_ids)]) == pfx_ids:
                return rcache.restore_slot_from_hybrid_cache(slot_id, c_pfx)
            return 0

        pfx_rolling, _ = run_qwen3_decode_rolling(
            model,
            eng.tokenizer,
            pfx_enc,
            pfx_grams,
            pfx_schs,
            eng._finalize_item,
            eng._select_tokens_from_hidden,
            B_slots=2,
            Cap=400,
            max_tokens=36,
            temperature=0.0,
            gdn_state_mode="fp32",
            prefix_restore_fn=_restore_pfx,
        )
        for i, (ref, got) in enumerate(zip(pfx_refs, pfx_rolling)):
            _assert_parity_or_near_tie(model, pfx_enc[i], ref.token_ids, got.token_ids, constrained=True, label=f"prefix row {i}")
    finally:
        eng.close()


def test_rolling_loop_abort_and_direct_forward_hidden_rolling(tmp_path: Path) -> None:
    """Verify `detect_catastrophic_token_loop` aborts runaway repetition and `forward_hidden_rolling` matches step-by-step `B=1`."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    w = _make_synthetic_qwen3_weights(cfg, seed=11)
    model = FastQwen3Model(cfg, w, enable_fusion=True)
    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0, max_prefix_cache_entries=0)
    try:
        # 1. Direct forward_hidden_rolling vs B=1 forward_hidden
        p = [10, 20, 30, 40, 50]
        c_b1 = model.make_cache(gdn_state_mode="fp32")
        h_pf_b1 = model.forward_hidden(mx.array([p], dtype=mx.int32), c_b1)
        h_s1_b1 = model.forward_hidden(mx.array([[61]], dtype=mx.int32), c_b1)

        rc = RollingHybridCache(model, b_slots=2, cap=32, gdn_state_mode="fp32")
        h_pf_rc = rc.prefill_slots([1], [p])
        h_s1_rc = forward_hidden_rolling(model, rc, mx.array([[61]], dtype=mx.int32), [1], [5], [6])
        mx.eval(h_pf_b1, h_s1_b1, h_pf_rc, h_s1_rc)
        # Prefill is exact today (0 steps on M5 and M4 Pro). After one decode token the fused slot GDN path and the
        # unfused B=1 path round differently: 8 (M5) / 10 (M4 Pro) bf16 steps at |x|~1.2, the same size a one-step
        # nudge of every GDN q/k produces (median 9 / 12.5). Bound 16 steps; a wrong slot, a valid length or position off
        # by one, or zeroed/swapped slot state measured 59-397 steps (2026-11-28).
        _assert_within_bf16_steps(h_pf_rc[0], h_pf_b1[0, -1], max_steps=2.0, label="prefill hidden")
        _assert_within_bf16_steps(h_s1_rc[0, 0], h_s1_b1[0, 0], max_steps=16.0, label="decode-step hidden")

        # 2. Catastrophic loop abort (constant token 77 forced by select_tokens_fn -> aborts before max_tokens=64)
        def _loop_select(_h, need_rows, _row_count, **_kw):
            return {r: 77 for r in need_rows}, {r: None for r in need_rows}, 0

        items, stats = run_qwen3_decode_rolling(
            model,
            eng.tokenizer,
            [[10, 11, 12], [13, 14, 15]],
            [None, None],
            [None, None],
            eng._finalize_item,
            _loop_select,
            B_slots=2,
            Cap=128,
            max_tokens=64,
        )
        assert stats["loop_aborts"] == 2
        assert all(16 <= len(it.token_ids) < 64 for it in items)

        # 3. Engine.generate_batch(..., rolling=True) integration parity vs sequential B=1
        batch_prompts = [
            f"Record {i}: tax year 2024 status active" + (" extra detail" * (i % 4))
            for i in range(6)
        ]
        batch_schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer", "enum": [1, 2]}},
            "required": ["ok", "n"],
            "additionalProperties": False,
        }
        seq_ref = [
            eng.generate(p, system_prompt="Extract status.", json_schema=batch_schema, max_tokens=24, temperature=0.0, speculative=False)
            for p in batch_prompts
        ]
        res_roll = eng.generate_batch(
            batch_prompts,
            system_prompt="Extract status.",
            json_schema=batch_schema,
            max_tokens=24,
            temperature=0.0,
            batch_size=3,
            rolling=True,
        )
        assert res_roll.stats.get("rolling") is True
        assert [it.token_ids for it in res_roll.items] == [it.token_ids for it in seq_ref]
    finally:
        eng.close()


def test_rolling_auto_routing_slot_bounds(tmp_path: Path) -> None:
    """`rolling="auto"` engages rolling only for 16-64 slots on an auto-rolling host; `rolling=True` is unaffected."""
    from types import SimpleNamespace

    import fast_qwen3.engine as fq_engine

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=5), enable_fusion=True)
    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0, max_prefix_cache_entries=0)
    eng._rolling_auto_host = True  # route as on a Base M5 with <= 28 GB, whatever host runs the test
    eng._memory_governor.adapt = lambda b_slots, **_kw: SimpleNamespace(b_slots=b_slots)  # host-independent slots
    hi = fq_engine._ROLLING_AUTO_MAX_B
    prompts = [f"Doc {i}" for i in range(hi + 1)]
    try:

        def path(rolling: bool | str, batch_size: int) -> str:
            res = eng.generate_batch(prompts, max_tokens=2, temperature=0.0, batch_size=batch_size, rolling=rolling)
            return str(res.stats.get("decode_path"))

        assert path("auto", hi) == "rolling"
        assert path("auto", hi + 1) == "static"
        assert path("auto", fq_engine._ROLLING_AUTO_MIN_B - 1) == "static"
        assert path(True, hi + 1) == "rolling"
        assert path(False, hi) == "static"
    finally:
        eng.close()


def test_rolling_restore_slot_from_q4_quarot_inverts_fwht64_b16_cpu(tmp_path: Path) -> None:
    """Verify `fs-17jb`: `restore_slot_from_hybrid_cache` inverts `FWHT-64` on `q4_quarot` across `B=16` and `_resolve_kv_i8` has no blind `B>=32` trigger."""
    from fast_shared.kv_quant import get_hadamard_bank

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        tok = _make_tiny_byte_tokenizer(tmp_path)
        cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
        w = _make_synthetic_qwen3_weights(cfg, seed=23)
        model = FastQwen3Model(cfg, w, enable_fusion=True)

        # 48 tokens exercises sink + sealed Q4_QuaRot + BF16 hot window inside QuantizedKVCache.
        prefix_ids = [12 + (i * 5) % 180 for i in range(48)]
        c_bf16 = model.make_cache(kv_step=64, kv_i8="bf16", gdn_state_mode="fp32", batch_size=1)
        c_q4 = model.make_cache(kv_step=64, kv_i8="q4_quarot", gdn_state_mode="fp32", batch_size=1)
        _ = model.forward_hidden(mx.array([prefix_ids], dtype=mx.int32), c_bf16)
        _ = model.forward_hidden(mx.array([prefix_ids], dtype=mx.int32), c_q4)

        kv_q4 = next(e for e in c_q4 if hasattr(e, "_qcache"))
        kv_bf = next(e for e in c_bf16 if hasattr(e, "keys"))
        assert kv_q4.use_quarot is True and kv_q4._qcache is not None
        assert kv_q4.offset == 48 and kv_bf.offset == 48

        # Expected unrotated (k_dq, v_dq) from manual inverse FWHT-64
        k_rot, v_rot = kv_q4._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
        bank = get_hadamard_bank(int(k_rot.shape[-1]))
        k_exp = bank.transform(k_rot, inverse=True)
        v_exp = bank.transform(v_rot, inverse=True)
        mx.eval(k_rot, v_rot, k_exp, v_exp, kv_bf.keys, kv_bf.values)

        # Restore into all B=16 slots of RollingHybridCache
        rc_q4 = RollingHybridCache(model, b_slots=16, cap=64, gdn_state_mode="fp32")
        rc_bf = RollingHybridCache(model, b_slots=16, cap=64, gdn_state_mode="fp32")
        for sid in range(16):
            assert rc_q4.restore_slot_from_hybrid_cache(sid, c_q4) == 48
            assert rc_bf.restore_slot_from_hybrid_cache(sid, c_bf16) == 48

        rkv_q4 = next(e for e in rc_q4.layer_caches if isinstance(e, RollingKVCache))
        rkv_bf = next(e for e in rc_bf.layer_caches if isinstance(e, RollingKVCache))
        mx.eval(rkv_q4.k_buf, rkv_q4.v_buf, rkv_bf.k_buf, rkv_bf.v_buf)

        k_exp_t = k_exp[0].transpose(1, 0, 2)  # [48, n_kv, hd]
        v_exp_t = v_exp[0].transpose(1, 0, 2)
        k_rot_t = k_rot[0].transpose(1, 0, 2)
        for sid in range(16):
            # Bit-exact match against inverse-FWHT reference
            assert float(mx.max(mx.abs(rkv_q4.k_buf[sid, :48].astype(mx.float32) - k_exp_t.astype(mx.float32))).item()) == 0.0
            assert float(mx.max(mx.abs(rkv_q4.v_buf[sid, :48].astype(mx.float32) - v_exp_t.astype(mx.float32))).item()) == 0.0
            # Confirm un-inverted rotated basis would have differed drastically vs BF16 reference
            diff_inv = float(mx.mean(mx.abs(rkv_q4.k_buf[sid, :48].astype(mx.float32) - rkv_bf.k_buf[sid, :48].astype(mx.float32))).item())
            diff_rot = float(mx.mean(mx.abs(k_rot_t.astype(mx.float32) - rkv_bf.k_buf[sid, :48].astype(mx.float32))).item())
            assert diff_inv < 0.2 * diff_rot, f"slot {sid}: inverted diff {diff_inv} not much smaller than rotated {diff_rot}"

        # Decode one next token across all 16 slots and verify hidden parity vs BF16 rolling reference
        next_toks = mx.array([[50 + sid] for sid in range(16)], dtype=mx.int32)
        slots = list(range(16))
        pos = [48] * 16
        vlens = [49] * 16
        h_q4 = forward_hidden_rolling(model, rc_q4, next_toks, slots, pos, vlens, max_valid=49)
        h_bf = forward_hidden_rolling(model, rc_bf, next_toks, slots, pos, vlens, max_valid=49)
        mx.eval(h_q4, h_bf)
        a = np.asarray(h_q4[:, 0, :].astype(mx.float32))
        b = np.asarray(h_bf[:, 0, :].astype(mx.float32))
        cos_per_slot = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
        assert float(np.min(cos_per_slot)) >= 0.999, f"min_cos={float(np.min(cos_per_slot)):.6f}"

        # Guard check: _resolve_kv_i8 never blindly forces q4_quarot on B >= 32 at short/medium ctx
        eng = FastQwen3Engine(model=model, tokenizer=tok, kv_i8="auto", warmup=False, prefix_cache_mb=0)
        try:
            for is_a10 in (False, True):
                for is_low in (False, True):
                    eng._is_apple10 = is_a10
                    eng._is_low_ram = is_low
                    assert eng._resolve_kv_i8(32, 512) == "bf16"
                    assert eng._resolve_kv_i8(32, 2048) == "bf16"
                    assert eng._resolve_kv_i8(32, 4096) == "bf16"
                    # Pressure-only cutoff still triggers q4_quarot cleanly when B*ctx >= cutoff
                    p_cut = 262_144 if is_low else 524_288
                    assert eng._resolve_kv_i8(32, p_cut // 32) == "q4_quarot"
        finally:
            eng.close()
    finally:
        mx.set_default_device(prev_dev)
