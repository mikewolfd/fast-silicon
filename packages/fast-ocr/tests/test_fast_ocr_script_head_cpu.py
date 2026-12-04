"""Pure-CPU unit tests for zero-extra-RAM permuted tied lm_head slicing and CJK fallback (fs-wrl7)."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_ocr.ovis_engine import (
    _has_non_latin_script,
    should_use_latin_head_slice,
)
from fast_ocr.types import OCRBox, OCRLine, OCRResult
from fast_qwen3.model import DeltaSlotCache, FastQwen3Model, GrowingKVCache, PermutedTiedEmbedding, Qwen3Config
from fast_qwen3.mtp_drafter import verify_draft_sequence_b1


def _make_tiny_tied_model(*, quantize: bool = False, seed: int = 19) -> tuple[Qwen3Config, FastQwen3Model]:
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=128,
        tie_word_embeddings=True,
        full_attention_interval=2,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.5,
    )
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def rw(od: int, idim: int) -> mx.array:
        return (mx.random.normal((od, idim)) * 0.05).astype(mx.bfloat16)

    def rn(dim: int) -> mx.array:
        return (mx.ones((dim,), dtype=mx.float32) + mx.random.normal((dim,)) * 0.01).astype(mx.bfloat16)

    weights: dict[str, mx.array] = {
        "model.embed_tokens.weight": rw(v, h),
        "model.norm.weight": rn(h),
    }
    if quantize:
        wq, sc, bi = mx.quantize(weights["model.embed_tokens.weight"], group_size=64, bits=8)
        weights["model.embed_tokens.weight"] = wq
        weights["model.embed_tokens.scales"] = sc
        weights["model.embed_tokens.biases"] = bi

    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        weights[f"{px}.input_layernorm.weight"] = rn(h)
        weights[f"{px}.post_attention_layernorm.weight"] = rn(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            weights[f"{gpx}.in_proj_qkv.weight"] = rw(conv_dim, h)
            weights[f"{gpx}.in_proj_z.weight"] = rw(v_dim, h)
            weights[f"{gpx}.in_proj_b.weight"] = rw(cfg.linear_num_value_heads, h)
            weights[f"{gpx}.in_proj_a.weight"] = rw(cfg.linear_num_value_heads, h)
            weights[f"{gpx}.out_proj.weight"] = rw(h, v_dim)
            weights[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05).astype(mx.bfloat16)
            weights[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            weights[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            weights[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            weights[f"{apx}.q_proj.weight"] = rw(2 * q_dim, h)
            weights[f"{apx}.k_proj.weight"] = rw(kv_dim, h)
            weights[f"{apx}.v_proj.weight"] = rw(kv_dim, h)
            weights[f"{apx}.o_proj.weight"] = rw(h, q_dim)
            weights[f"{apx}.q_norm.weight"] = rn(cfg.head_dim)
            weights[f"{apx}.k_norm.weight"] = rn(cfg.head_dim)
        mpx = f"{px}.mlp"
        weights[f"{mpx}.gate_proj.weight"] = rw(inter, h)
        weights[f"{mpx}.up_proj.weight"] = rw(inter, h)
        weights[f"{mpx}.down_proj.weight"] = rw(h, inter)

    mx.eval(*weights.values())
    return cfg, FastQwen3Model(cfg, weights, enable_fusion=False)


def _vision_res(text: str, conf: float = 0.95) -> OCRResult:
    lines = (OCRLine(text=text, confidence=conf, box=OCRBox(0.1, 0.1, 0.9, 0.2)),)
    return OCRResult(text=text, raw_text=text, backend_used="apple-vision:accurate:b3", lines=lines)


def test_permuted_tied_embedding_parity_dense_and_quantized() -> None:
    for quant in (False, True):
        cfg, m_ref = _make_tiny_tied_model(quantize=quant, seed=23)
        _, m_perm = _make_tiny_tied_model(quantize=quant, seed=23)
        rng = np.random.default_rng(7)
        perm_to_old = rng.permutation(cfg.vocab_size).astype(np.int32)
        k_lead = 64
        m_perm.install_leading_vocab_permutation(perm_to_old, k_lead)
        assert isinstance(m_perm.embed_tokens, PermutedTiedEmbedding)
        assert m_perm.leading_vocab_k == k_lead
        assert m_perm.has_full_vocab_fallback is True

        toks = mx.array([[0, 5, 63, 64, 127]], dtype=mx.int32)
        e_ref = m_ref.embed_tokens(toks)
        e_perm = m_perm.embed_tokens(toks)
        mx.eval(e_ref, e_perm)
        assert np.max(np.abs(np.asarray(e_ref.astype(mx.float32)) - np.asarray(e_perm.astype(mx.float32)))) == 0.0

        h = mx.random.normal((1, 2, cfg.hidden_size), dtype=mx.bfloat16)
        l_ref = m_ref.project_logits(h)
        m_perm.set_leading_vocab_slice(False)
        l_full_perm = m_perm.project_logits(h)
        m_perm.set_leading_vocab_slice(True)
        l_slice = m_perm.project_logits(h)
        l_fb = m_perm.project_logits(h, full_vocab=True)
        cand_ids = mx.array([int(perm_to_old[0]), int(perm_to_old[63]), int(perm_to_old[100])], dtype=mx.int32)
        f32_ref = m_ref.project_candidate_logits_fp32(h, cand_ids)
        f32_perm = m_perm.project_candidate_logits_fp32(h, cand_ids)
        mx.eval(l_ref, l_full_perm, l_slice, l_fb, f32_ref, f32_perm)

        np_ref = np.asarray(l_ref.astype(mx.float32))
        np_fp = np.asarray(l_full_perm.astype(mx.float32))
        np_sl = np.asarray(l_slice.astype(mx.float32))
        np_fb = np.asarray(l_fb.astype(mx.float32))
        assert np.max(np.abs(np_fp - np_ref[:, :, perm_to_old])) == 0.0
        assert np.max(np.abs(np_fb - np_ref[:, :, perm_to_old])) == 0.0
        assert l_slice.shape[-1] == k_lead
        assert np.max(np.abs(np_sl - np_ref[:, :, perm_to_old[:k_lead]])) == 0.0
        assert np.max(np.abs(np.asarray(f32_ref) - np.asarray(f32_perm))) == 0.0


def test_should_use_latin_head_slice_whitelist_blocks_garbled_cjk_and_schema() -> None:
    assert _has_non_latin_script("Revenue rose 4.2% \u2192 $10M \u2713") is False
    assert _has_non_latin_script("Vietnamese pho\u1ed7 Latin") is False
    assert _has_non_latin_script("\u5173\u4e8e2026\u5e74\u8d22\u653f\u9884\u7b97") is True

    clean_en = _vision_res("United States Supreme Court Opinion 25-95 argued October 2025", conf=0.96)
    assert should_use_latin_head_slice(clean_en) is True
    assert should_use_latin_head_slice(clean_en, schema={"type": "object"}) is False
    assert should_use_latin_head_slice(clean_en, temperature=0.2) is False

    # Confident English Vision output with <= 2% stray Cyrillic homoglyph misread (e.g. 'р' for italic 'p') still routes.
    en_base = "Regression parameter estimate p = 0.012 across ninety financial institutions in sample A " * 2
    stray_cyr = _vision_res(en_base + "\u0440", conf=0.95)
    assert should_use_latin_head_slice(stray_cyr) is True
    # Any hard non-Latin script character (CJK / Arabic) in Vision output blocks immediately.
    assert should_use_latin_head_slice(_vision_res(en_base + "\u4e2d", conf=0.95)) is False
    assert should_use_latin_head_slice(_vision_res(en_base + "\u0639", conf=0.95)) is False
    # Genuine Cyrillic (> 2%) is also blocked.
    assert should_use_latin_head_slice(_vision_res("Short \u0420\u043e\u0441\u0441\u0438\u044f Cyrillic mixed", conf=0.95)) is False

    # Simulated default en-US Vision garble on CJK text observed on Apple Vision: must NOT route to Latin slice.
    garble_cjk_1 = _vision_res("*\u00b72026$M\u00cb\u00b7# | -#^##41128451Z\u00d1#*4.8%\u2022", conf=0.88)
    garble_cjk_2 = _vision_res("#7## 031002400118", conf=0.90)
    low_conf = _vision_res("Mostly readable ASCII prose with enough characters", conf=0.55)
    assert should_use_latin_head_slice(garble_cjk_1) is False
    assert should_use_latin_head_slice(garble_cjk_2) is False
    assert should_use_latin_head_slice(low_conf) is False
    assert should_use_latin_head_slice(None, native_pdf_text=None) is False
    assert should_use_latin_head_slice(None, native_pdf_text="Section 101 clean ASCII text exceeding twenty chars.") is True
    assert should_use_latin_head_slice(None, native_pdf_text=en_base + "\u0440") is False


def test_verify_draft_sequence_margin_and_byte_fallback_auto_latches() -> None:
    cfg, model = _make_tiny_tied_model(quantize=True, seed=41)
    # Put token 90 (outside leading_k=64) in the tail and force weight[90] high so tail token wins step 1.
    tail_tok = 90
    lead_tokens = [i for i in range(cfg.vocab_size) if i != tail_tok]
    perm_to_old = np.array(lead_tokens[:64] + [tail_tok] + lead_tokens[64:], dtype=np.int32)
    old_to_perm = np.empty(cfg.vocab_size, dtype=np.int32)
    old_to_perm[perm_to_old] = np.arange(cfg.vocab_size, dtype=np.int32)

    cache_ref = model.make_cache(kv_step=64, batch_size=1)
    inp0 = mx.array([[1, 2, 3]], dtype=mx.int32)
    _ = model.forward_hidden(inp0, cache_ref)

    model_slice_cfg, model_slice = _make_tiny_tied_model(quantize=True, seed=41)
    assert model_slice_cfg.vocab_size == cfg.vocab_size
    model_slice.install_leading_vocab_permutation(perm_to_old, 64)
    model_slice.set_leading_vocab_slice(True)
    cache_sl = model_slice.make_cache(kv_step=64, batch_size=1)
    _ = model_slice.forward_hidden(inp0, cache_sl)

    drafts = [4, 5, 6]
    # Run reference verify over unpermuted full vocab.
    ref_emitted, _, _ = verify_draft_sequence_b1(
        model,
        cache_ref,
        3,
        drafts,
        pick_token_gpu_fn=lambda _s, top1, _st, _lz: int(top1),
        stop_token_ids=frozenset({999}),
    )

    # Artificially force fallback on ALL drafted steps by marking argmax perm index as a byte-fallback token,
    # verifying 100% identical emitted original token IDs and callback firing!
    fb_count = 0

    def _on_fb() -> None:
        nonlocal fb_count
        fb_count += 1

    sl_emitted, _, _ = verify_draft_sequence_b1(
        model_slice,
        cache_sl,
        3,
        drafts,
        pick_token_gpu_fn=lambda _s, top1, _st, _lz: int(perm_to_old[top1]),
        stop_token_ids=frozenset({999}),
        slice_fallback_margin=100.0,
        slice_leading_k=64,
        on_slice_fallback=_on_fb,
    )
    assert sl_emitted == ref_emitted
    assert fb_count >= 1


def test_permuted_tied_embedding_lead_override_x4v_cpu() -> None:
    cfg, m = _make_tiny_tied_model(quantize=True, seed=31)
    _, m_dense = _make_tiny_tied_model(quantize=False, seed=31)
    bf16_w = m_dense.embed_tokens.weight
    rng = np.random.default_rng(11)
    perm_to_old = rng.permutation(cfg.vocab_size).astype(np.int32)
    k_lead = 64
    m.install_leading_vocab_permutation(perm_to_old, k_lead)
    pe = m.embed_tokens
    assert isinstance(pe, PermutedTiedEmbedding) and not pe.has_lead_override

    h = mx.random.normal((1, 2, cfg.hidden_size), dtype=mx.bfloat16)
    m.set_leading_vocab_slice(True)
    base_slice = m.project_logits(h)
    base_full = m.project_logits(h, full_vocab=True)
    toks = mx.array([[0, 5, 63, 64, 127]], dtype=mx.int32)
    base_lookup = pe(toks)
    mx.eval(base_slice, base_full, base_lookup)

    lead_rows = mx.take(bf16_w, mx.array(perm_to_old[:k_lead], dtype=mx.int32), axis=0)

    # Same-bits override quantized from the BF16 rows must be bit-identical to the base slice views
    # (row-wise quantization commutes with row selection).
    w8, s8, b8 = mx.quantize(lead_rows, group_size=64, bits=8)
    pe.attach_lead_override(w8, s8, b8, bits=8, group_size=64)
    same_bits_slice = m.project_logits(h)
    mx.eval(same_bits_slice)
    assert np.max(np.abs(np.asarray(same_bits_slice.astype(mx.float32)) - np.asarray(base_slice.astype(mx.float32)))) == 0.0

    # The x4v shape: a W4 override scores the slice; lookup and full-vocab fallback keep base tensors.
    w4, s4, b4 = mx.quantize(lead_rows, group_size=64, bits=4)
    pe.attach_lead_override(w4, s4, b4, bits=4, group_size=64)
    ovr_slice = m.project_logits(h)
    ovr_full = m.project_logits(h, full_vocab=True)
    ovr_lookup = pe(toks)
    manual = mx.quantized_matmul(h, w4, scales=s4, biases=b4, transpose=True, group_size=64, bits=4)
    mx.eval(ovr_slice, ovr_full, ovr_lookup, manual)
    assert ovr_slice.shape[-1] == k_lead
    assert np.max(np.abs(np.asarray(ovr_slice.astype(mx.float32)) - np.asarray(manual.astype(mx.float32)))) == 0.0
    assert np.max(np.abs(np.asarray(ovr_full.astype(mx.float32)) - np.asarray(base_full.astype(mx.float32)))) == 0.0
    assert np.max(np.abs(np.asarray(ovr_lookup.astype(mx.float32)) - np.asarray(base_lookup.astype(mx.float32)))) == 0.0

    # Wrong row count is rejected.
    try:
        pe.attach_lead_override(w4[:32], s4[:32], b4[:32], bits=4, group_size=64)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for wrong lead override row count")


def test_attach_script_head_lead_sidecar_pins_cpu(tmp_path: Any) -> None:
    import warnings as _warnings

    from fast_ocr.ovis_engine import attach_script_head_lead_sidecar, script_head_perm_sha256
    from fast_ocr.paths import SCRIPT_HEAD_LEAD_FILENAME

    cfg, m = _make_tiny_tied_model(quantize=True, seed=37)
    _, m_dense = _make_tiny_tied_model(quantize=False, seed=37)
    rng = np.random.default_rng(13)
    perm_to_old = rng.permutation(cfg.vocab_size).astype(np.int32)
    k_lead = 64
    m.install_leading_vocab_permutation(perm_to_old, k_lead)

    # No sidecar file: a clean no-op.
    assert attach_script_head_lead_sidecar(m, tmp_path, perm_to_old, k_lead) is False
    assert m.embed_tokens.has_lead_override is False

    lead_rows = mx.take(m_dense.embed_tokens.weight, mx.array(perm_to_old[:k_lead], dtype=mx.int32), axis=0)
    w4, s4, b4 = mx.quantize(lead_rows, group_size=64, bits=4)
    side = tmp_path / SCRIPT_HEAD_LEAD_FILENAME

    def _write(meta: dict[str, str]) -> None:
        mx.save_safetensors(
            str(side),
            {"script_head_lead.weight": w4, "script_head_lead.scales": s4, "script_head_lead.biases": b4},
            metadata=meta,
        )

    good_meta = {
        "k": str(k_lead),
        "bits": "4",
        "group_size": "64",
        "mode": "affine",
        "perm_sha256": script_head_perm_sha256(perm_to_old),
    }

    # A sidecar pinned to a different permutation is staging drift: skipped with a warning.
    _write({**good_meta, "perm_sha256": "0" * 64})
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        assert attach_script_head_lead_sidecar(m, tmp_path, perm_to_old, k_lead) is False
    assert m.embed_tokens.has_lead_override is False
    assert any("perm_sha256" in str(w.message) for w in caught)

    _write({**good_meta, "k": str(k_lead + 64)})
    with _warnings.catch_warnings(record=True):
        _warnings.simplefilter("always")
        assert attach_script_head_lead_sidecar(m, tmp_path, perm_to_old, k_lead) is False

    _write(good_meta)
    assert attach_script_head_lead_sidecar(m, tmp_path, perm_to_old, k_lead) is True
    pe = m.embed_tokens
    assert pe.has_lead_override and pe.lead_bits == 4 and pe.lead_group_size == 64

    h = mx.random.normal((1, 2, cfg.hidden_size), dtype=mx.bfloat16)
    m.set_leading_vocab_slice(True)
    got = m.project_logits(h)
    manual = mx.quantized_matmul(h, w4, scales=s4, biases=b4, transpose=True, group_size=64, bits=4)
    mx.eval(got, manual)
    assert np.max(np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(manual.astype(mx.float32)))) == 0.0
