"""CPU unit tests for Qwen4-35B-A3B opt-in vision tower, multimodal MTP prefill, and sequential OCR escalation (fs-ygtw)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

from fast_qwen4.engine import FastQwen4Engine, GenerationItem
from fast_qwen4.model import Qwen4Config, Qwen4LanguageModel
from fast_qwen4.vision import (
    QWEN4_IMAGE_TOKEN_ID,
    QWEN4_OCR_PROMPT,
    QWEN4_VISION_END_ID,
    QWEN4_VISION_START_ID,
    VisionWeightsMissingError,
    build_multimodal_embeddings,
    build_qwen4_multimodal_prompt,
    escalate_flagged_ocr_pages,
    qwen4_multimodal_prefill,
    should_escalate_ocr_result,
    strip_ocr_wrapper,
)


class _TinyTok:
    bos_token_id = 1
    eos_token_id = 2
    endoftext_id = 2
    mapped_vocab_size = 64

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        if text == "<|im_start|>":
            return [3]
        if text == "<|im_end|>":
            return [4]
        return [10 + (ord(ch) % 20) for ch in text[:4]]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (int(t) % 26)) for t in ids)


class _StubVisionModel:
    spatial_merge_size = 2

    class cfg:
        patch_size = 16
        spatial_merge_size = 2

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self.calls = 0

    def __call__(self, px: mx.array, grids: list[tuple[int, int, int]]) -> mx.array:
        self.calls += 1
        n_vis = sum((t * h * w) // 4 for t, h, w in grids)
        return mx.ones((n_vis, self.hidden_size), dtype=mx.bfloat16) * 0.25


def _tiny_qwen4_config() -> Qwen4Config:
    return Qwen4Config(
        vocab_size=248320,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hc_count=2,
        hc_lowrank=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        ple_layer_ids=[],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=64,
        indexer_compress_ratio=4,
        bos_token_id=1,
        eos_token_id=2,
        partial_rotary_factor=1.0,
        max_position_embeddings=2048,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [4, 2, 2],
            "mrope_interleaved": True,
        },
        mtp={"num_nextn_predict_layers": 1, "rope_theta": 10000.0},
    )


def test_strip_ocr_wrapper_and_prompt_builder_cpu() -> None:
    assert strip_ocr_wrapper("```markdown\nHello\nworld\n```") == "Hello\nworld"
    assert strip_ocr_wrapper("Plain text") == "Plain text"
    assert "left page first" in QWEN4_OCR_PROMPT.lower()
    assert "no introductory remarks" in QWEN4_OCR_PROMPT.lower()

    tok = _TinyTok()
    ids = build_qwen4_multimodal_prompt(tok, 5, "Read this")
    s_idx = ids.index(QWEN4_VISION_START_ID)
    e_idx = ids.index(QWEN4_VISION_END_ID)
    assert e_idx - s_idx == 6
    assert ids[s_idx + 1 : e_idx] == [QWEN4_IMAGE_TOKEN_ID] * 5


def test_load_vision_default_false_and_missing_raises_cpu() -> None:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        cfg = _tiny_qwen4_config()
        model = Qwen4LanguageModel(cfg, load_mtp=False)
        model.active_vocab_size = 64
        eng = FastQwen4Engine(model=model, tokenizer=_TinyTok(), load_mtp=False)
        try:
            assert eng.vision_model is None
            with pytest.raises(VisionWeightsMissingError):
                eng.ensure_vision_loaded()
        finally:
            eng.close()
    finally:
        mx.set_default_device(prev)


def test_multimodal_prefill_and_generate_vlm_serial_vs_mtp_parity_cpu() -> None:
    """Verify M-RoPE multimodal prefill, chunked MTP warming, and exact serial vs Lightning MTP parity."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(7)
        cfg = _tiny_qwen4_config()
        model = Qwen4LanguageModel(cfg, load_mtp=True)
        model.active_vocab_size = 64
        vis = _StubVisionModel(cfg.hidden_size)
        tok = _TinyTok()
        eng = FastQwen4Engine(
            model=model,
            tokenizer=tok,
            vision_model=vis,
            load_mtp=True,
            prefill_chunk_size=16,
        )
        try:
            # Verify embedding splice replaces exact contiguous image_token_id span.
            p_ids = build_qwen4_multimodal_prompt(tok, 4, "hi")
            v_emb = mx.full((4, cfg.hidden_size), 3.5, dtype=mx.bfloat16)
            spliced = build_multimodal_embeddings(model, p_ids, v_emb)
            mx.eval(spliced)
            idx0 = p_ids.index(QWEN4_IMAGE_TOKEN_ID)
            assert np.allclose(np.asarray(spliced[0, idx0 : idx0 + 4].astype(mx.float32)), 3.5, atol=1e-2)

            img = Image.new("RGB", (64, 64), "white")
            res_serial = eng.ocr_image(
                img,
                prompt="Read",
                max_tokens=10,
                min_pixels=1024,
                max_pixels=4096,
                speculative=False,
                loop_abort=False,
            )
            res_mtp = eng.ocr_image(
                img,
                prompt="Read",
                max_tokens=10,
                min_pixels=1024,
                max_pixels=4096,
                speculative=True,
                loop_abort=False,
            )
            assert res_serial.token_ids == res_mtp.token_ids
            assert res_serial.text == res_mtp.text
            assert res_serial.prompt_tokens == res_mtp.prompt_tokens
            assert eng.last_mtp_stats is not None
            assert vis.calls == 2
        finally:
            eng.close()
            assert eng.vision_model is None
    finally:
        mx.set_default_device(prev)


def test_should_escalate_and_sequential_handoff_order_cpu() -> None:
    """Verify Probe-2 low_conf_frac > 0.08 routing and strict Ovis-unload-before-Qwen4-load handoff."""

    @dataclass
    class _FakeOCRRes:
        text: str
        raw_text: str
        backend_used: str = "ovis:x4v"
        finish_reason: str = "stop"
        metadata: dict[str, Any] = field(default_factory=dict)

    # Probe-2 exact confidence values: 2 non-wins skipped, 3 true wins escalated.
    r_math = _FakeOCRRes("m", "m", metadata={"logprob_confidence": {"low_conf_frac": 0.0013, "mean_margin": 11.02}})
    r_clean = _FakeOCRRes("c", "c", metadata={"logprob_confidence": {"low_conf_frac": 0.0263, "mean_margin": 8.05}})
    r_gdpr = _FakeOCRRes("g", "g", metadata={"logprob_confidence": {"low_conf_frac": 0.1263, "mean_margin": 6.13}})
    r_hand = _FakeOCRRes("h", "h", metadata={"logprob_confidence": {"low_conf_frac": 0.2572, "mean_margin": 3.95}})

    assert should_escalate_ocr_result(r_math)[0] is False
    assert should_escalate_ocr_result(r_clean)[0] is False
    assert should_escalate_ocr_result(r_gdpr)[0] is True
    assert should_escalate_ocr_result(r_hand)[0] is True

    imgs = [Image.new("RGB", (32, 32), "white") for _ in range(4)]

    # Zero flagged pages -> never calls release or loads Qwen4!
    events: list[str] = []
    merged_clean, sum_clean = escalate_flagged_ocr_pages(
        [r_math, r_clean],
        imgs[:2],
        release_ovis_fn=lambda: events.append("release_ovis"),
        engine_factory=lambda *_a, **_kw: events.append("load_qwen4"),
    )
    assert events == []
    assert sum_clean["escalated_count"] == 0
    assert merged_clean[0].text == "m"

    # Mixed batch -> strictly releases Ovis BEFORE loading Qwen4 with load_vision=True!
    class _FakeQ4Engine:
        model_name = "Qwen4-35B-A3B-test"
        last_mtp_stats = {"mean_accepted": 2.4}

        def __init__(self, model_dir: Any, *, load_vision: bool = False, **_kw: Any) -> None:
            assert load_vision is True
            events.append("load_qwen4")

        def __enter__(self) -> "_FakeQ4Engine":
            return self

        def __exit__(self, *_a: Any) -> None:
            events.append("close_qwen4")

        def ocr_image(self, _img: Any, **_kw: Any) -> GenerationItem:
            events.append("ocr_page")
            return GenerationItem("ESCALATED_TEXT", [1, 2], "stop", None, prompt_tokens=100, completion_tokens=2)

    merged, summary = escalate_flagged_ocr_pages(
        [r_math, r_gdpr, r_clean, r_hand],
        imgs,
        release_ovis_fn=lambda: events.append("release_ovis"),
        engine_factory=_FakeQ4Engine,
    )
    assert events == ["release_ovis", "load_qwen4", "ocr_page", "ocr_page", "close_qwen4"]
    assert summary["escalated_indices"] == [1, 3]
    assert merged[0].text == "m"
    assert merged[1].text == "ESCALATED_TEXT"
    assert merged[1].metadata["qwen4_vlm_escalation"]["escalated"] is True
    assert merged[2].text == "c"
    assert merged[3].text == "ESCALATED_TEXT"


def test_qsa_rope_offset_delta_boundary_block_and_sparse_parity_cpu() -> None:
    """Verify `BatchQSAKVCache.rope_offset_delta` matches explicit `position_ids` across prompt->decode boundary & sparse QSA (`fs-cf80`)."""
    from fast_qwen4.qsa import BatchQSAKVCache, Qwen4SparseAttention

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(123)
        attn = Qwen4SparseAttention(
            hidden_size=32,
            n_heads=2,
            n_kv_heads=1,
            head_dim=32,
            partial_rotary_factor=0.25,
            index_heads=2,
            index_head_dim=16,
            compress_ratio=4,
            block_topk=2,  # sparse triggers at complete > 2 (key_len >= 12)
        )
        attn.apply(lambda w: w.astype(mx.bfloat16))
        # Prompt of length 10 (NOT multiple of compress_ratio=4 -> decode step 2 crosses boundary block [8..11]!)
        prompt_len = 10
        rope_delta = -6
        pos_3d = mx.zeros((3, 1, prompt_len), dtype=mx.int32)
        # Distinct 3D M-RoPE coordinates for visual span [2..8) and text suffix [8..10)
        p_np = np.zeros((3, 1, prompt_len), dtype=np.int32)
        p_np[:, 0, 0] = 0
        p_np[:, 0, 1] = 1
        for k in range(6):
            p_np[0, 0, 2 + k] = 2
            p_np[1, 0, 2 + k] = 2 + (k // 3)
            p_np[2, 0, 2 + k] = 2 + (k % 3)
        p_np[:, 0, 8] = 2
        p_np[:, 0, 9] = 3
        # Check: next_rotary_pos = prompt_len + rope_delta = 10 - 6 = 4!
        pos_3d = mx.array(p_np, dtype=mx.int32)
        x_prompt = mx.random.normal((1, prompt_len, 32)).astype(mx.bfloat16)

        cache_ref = BatchQSAKVCache(1, 32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16)
        cache_delta = BatchQSAKVCache(1, 32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16)

        y_ref_p = attn(x_prompt, cache=cache_ref, position_ids=pos_3d)
        y_del_p = attn(x_prompt, cache=cache_delta, position_ids=pos_3d)
        mx.eval(y_ref_p, y_del_p)
        assert float(mx.max(mx.abs(y_ref_p - y_del_p)).item()) == 0.0

        cache_delta.rope_offset_delta = rope_delta
        # Also test append_b1 directly against append() across the boundary block [8..11] and [12..15]!
        cache_b1 = BatchQSAKVCache(1, 32, 1, 32, 16, compress_ratio=4, dtype=mx.bfloat16)
        _ = attn(x_prompt, cache=cache_b1, position_ids=pos_3d)
        cache_b1.rope_offset_delta = rope_delta

        for step in range(8):
            x_tok = mx.random.normal((1, 1, 32)).astype(mx.bfloat16)
            cur_pos = mx.array([[prompt_len + rope_delta + step]], dtype=mx.int32)
            y_ref = attn(x_tok, cache=cache_ref, position_ids=cur_pos)
            y_del = attn(x_tok, cache=cache_delta, position_ids=None)
            mx.eval(y_ref, y_del)
            diff = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_del.astype(mx.float32))).item())
            assert diff == 0.0, f"step={step} diff={diff}"

            # Mirror exact append_b1 write on cache_b1 and check pooled_keys match cache_ref bit-for-bit!
            k_step = cache_ref.k_buf[:, prompt_len + step : prompt_len + step + 1]
            v_step = cache_ref.v_buf[:, prompt_len + step : prompt_len + step + 1]
            ik_step = cache_ref.index_keys[:, prompt_len + step : prompt_len + step + 1]
            cache_b1.append_b1(k_step, v_step, ik_step, attn.indexer)
            comp = (prompt_len + step + 1) // 4
            if comp > 0:
                pdiff = float(
                    mx.max(
                        mx.abs(
                            cache_b1.pooled_keys[:, :comp].astype(mx.float32)
                            - cache_ref.pooled_keys[:, :comp].astype(mx.float32)
                        )
                    ).item()
                )
                assert pdiff == 0.0, f"step={step} pooled_keys diff={pdiff}"
        assert attn.indexer.sparse_select_calls >= 2
    finally:
        mx.set_default_device(prev)
