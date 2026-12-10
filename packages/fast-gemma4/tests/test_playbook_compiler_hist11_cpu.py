"""Pure-CPU contract, Dead-End Row 58 bypass, and parity tests for `playbook_compiler.extract_teacher_topk_logits` (`fs-bua3`)."""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_gemma4 import playbook_compiler as pc
from fast_shared import topk_metal as tm


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(20261210)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


class _ZeroLayerMockGemma4:
    """Zero-layer Gemma-4 mock isolating `lm_head` + `extract_teacher_topk_logits` Top-K on large vocab."""

    def __init__(self, *, vocab: int = 2048, d: int = 16, seed: int = 42) -> None:
        mx.random.seed(seed)
        self.num_layers = 0
        self.first_kv_shared = 0
        self.hidden_size = d
        self.window_size = 16
        self.softcap = 30.0
        self.eps = 1e-6
        self.act_dtype = mx.float32  # guard: allow-fp32
        self.layers: list[dict[str, Any]] = []
        emb = nn.Embedding(vocab, d)
        emb.weight = (mx.random.normal((vocab, d)) * (1.0 / math.sqrt(d))).astype(mx.float32)  # guard: allow-fp32
        self.embed_tokens = emb
        self.lm_head = emb
        self.embed_scale = mx.array(math.sqrt(d), dtype=mx.float32)  # guard: allow-fp32
        self.norm_w = mx.ones((d,), dtype=mx.float32)  # guard: allow-fp32
        mx.eval(emb.weight, self.embed_scale, self.norm_w)

    def _compute_embed_and_pli(self, toks: mx.array) -> tuple[mx.array, mx.array | None]:
        return self.embed_tokens(toks) * self.embed_scale, None


def test_extract_teacher_topk_row58_bypass_and_sorted_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `extract_teacher_topk_logits` bypasses T==1/small chunks and returns sorted exact top-K."""
    monkeypatch.delenv("FAST_SILICON_CPU_ONLY", raising=False)
    monkeypatch.setattr(tm, "_is_gpu_metal", lambda: True)

    calls: list[tuple[tuple[int, ...], int]] = []

    def _spy(scores: mx.array, complete: mx.array | None = None, *, k: int = 512, force_metal: bool = False) -> mx.array:
        calls.append((tuple(int(d) for d in scores.shape), int(k)))
        return tm._argpartition_topk_fallback(
            scores,
            mx.full(scores.shape[:-1], int(scores.shape[-1]), dtype=mx.int32) if complete is None else complete,
            int(k),
        )

    monkeypatch.setattr(pc, "hist11_fp16bin_topk_f32_metal", _spy)

    model = _ZeroLayerMockGemma4(vocab=2048, d=16, seed=101)
    rng = np.random.default_rng(7)

    # T==1 and T==8 answer spans MUST strictly bypass Hist11Exact (Dead-End Row 58)
    for n_ans in (1, 8):
        full_ids = rng.integers(0, 2048, size=4 + n_ans).tolist()
        out = pc.extract_teacher_topk_logits(model, full_ids, prompt_len=4, top_k=32, chunk_size=64)
        assert out["topk_ids"].shape == (n_ans, 32)
        assert out["topk_probs"].shape == (n_ans, 32)
    assert calls == []

    # Mixed chunks: n_ans=65 with chunk_size=64 -> chunk 0 (64, 2048) hits Hist11Exact, tail chunk (1, 2048) bypasses!
    full_ids_65 = rng.integers(0, 2048, size=4 + 65).tolist()
    out_h11 = pc.extract_teacher_topk_logits(
        model, full_ids_65, prompt_len=4, top_k=32, temperature=0.8, chunk_size=64
    )
    assert calls == [((64, 2048), 32)]

    # Verify strict descending probability ordering within every row
    probs_h11 = out_h11["topk_probs"]
    assert bool(np.all(probs_h11[:, :-1] >= probs_h11[:, 1:] - 1e-7))
    assert np.allclose(np.sum(probs_h11, axis=-1), 1.0, atol=1e-5)

    # Compare against forced FAST_SILICON_CPU_ONLY=1 stock argpartition fallback
    calls.clear()
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    out_ref = pc.extract_teacher_topk_logits(
        model, full_ids_65, prompt_len=4, top_k=32, temperature=0.8, chunk_size=64
    )
    assert calls == []
    assert np.array_equal(out_h11["topk_ids"], out_ref["topk_ids"])
    assert np.allclose(out_h11["topk_probs"], out_ref["topk_probs"], atol=0.0, rtol=0.0)
    assert abs(out_h11["gold_nll"] - out_ref["gold_nll"]) < 1e-6
    assert out_h11["top1_match_rate"] == out_ref["top1_match_rate"]
    assert abs(out_h11["mean_topk_mass"] - out_ref["mean_topk_mass"]) < 1e-6
