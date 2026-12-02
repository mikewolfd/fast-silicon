"""CPU tests for OCR-5 vectorized `gpu_argmax_conf` inside rolling and batched multimodal decode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

from fast_ocr.ovis_engine import FastOvisOCREngine
from fast_ocr.types import summarize_logprob_confidence
from fast_qwen3.kernels import gpu_argmax_conf, stats_to_logprob_margin
from fast_qwen3.model import DeltaSlotCache, GrowingKVCache
from fast_qwen3.multimodal_batch import batched_multimodal_generate
from fast_qwen3.multimodal_rolling import rolling_multimodal_generate


def _write_tiny_tokenizer(tok_dir: Path) -> Path:
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<|image_pad|>": 5,
    }
    for tok_s in ("Hello", "Ġworld", "!", "Ġtable", "Ġrow", "Ġloop"):
        if tok_s not in vocab:
            vocab[tok_s] = len(vocab)
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    tok.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<think>", special=True),
            AddedToken("</think>", special=True),
            AddedToken("<|image_pad|>", special=True),
        ]
    )
    tok.save(str(tok_dir / "tokenizer.json"))
    return tok_dir


@dataclass
class _MockCfg:
    hidden_size: int = 8
    rot_dims: int = 4
    rope_theta: float = 10000.0
    mrope_section: tuple[int, int, int] = (1, 1, 1)
    linear_key_head_dim: int = 32
    linear_conv_kernel_dim: int = 4
    head_dim: int = 64


class _ConfStatefulLM:
    """Deterministic mock LM with varying per-step top1/top2 logit margins and optional padded vocab tail."""

    def __init__(
        self,
        marker_to_seq: dict[int, list[int]],
        *,
        vocab_size: int = 128,
        vocab_pad: int = 0,
        eos_id: int = 0,
        nan_at: tuple[int, int] | None = None,
    ) -> None:
        self.cfg = _MockCfg()
        self.vocab_n = int(vocab_size)
        self.vocab_pad = int(vocab_pad)
        self.vocab_remap = None
        self.has_full_vocab_fallback = False
        self.marker_to_seq = marker_to_seq
        self.eos_id = int(eos_id)
        self.nan_at = nan_at

    def make_cache(
        self,
        *,
        kv_step: int = 64,
        kv_i8: Any = "bf16",
        gdn_state_mode: str = "fp32",
        batch_size: int = 1,
    ) -> list[Any]:
        return [DeltaSlotCache(state_mode="fp32"), GrowingKVCache(step=kv_step, kv_i8="bf16")]

    def embed_tokens(self, ids: mx.array) -> mx.array:
        b, s = int(ids.shape[0]), int(ids.shape[1])
        out = np.zeros((b, s, self.cfg.hidden_size), dtype=np.float32)
        out[:, :, 0] = np.asarray(ids).astype(np.float32)
        return mx.array(out, dtype=mx.bfloat16)

    def precompute_rope_trig(self, pos: mx.array) -> tuple[mx.array, mx.array]:
        b, s = int(pos.shape[0]), int(pos.shape[1])
        return mx.ones((b, 1, s, 2), dtype=mx.bfloat16), mx.zeros((b, 1, s, 2), dtype=mx.bfloat16)

    def forward_hidden(
        self,
        input_ids: mx.array | None,
        cache: list[Any],
        *,
        inputs_embeds: mx.array | None = None,
        valid_token_scale: mx.array | None = None,
        attn_mask: Any = None,
        rope_trig: Any = None,
        **_kw: Any,
    ) -> mx.array:
        emb = self.embed_tokens(input_ids) if input_ids is not None else inputs_embeds
        assert emb is not None
        b, s, h = int(emb.shape[0]), int(emb.shape[1]), int(emb.shape[2])
        emb_np = np.asarray(emb.astype(mx.float32))
        gdn, kv = cache[0], cache[1]

        rec_dense = gdn.rec_state
        if rec_dense is None:
            prev_marker = np.zeros((b,), dtype=np.float32)
            prev_step = np.zeros((b,), dtype=np.float32)
        else:
            st_np = np.asarray(rec_dense.astype(mx.float32))
            prev_marker = st_np[:, 0, 0, 0].copy()
            prev_step = st_np[:, 0, 1, 0].copy()

        out = np.zeros((b, s, h), dtype=np.float32)
        v_trace_np = np.zeros((b, s, 1, 4), dtype=np.float32)
        for r in range(b):
            for t in range(s):
                is_valid = True if valid_token_scale is None else (float(valid_token_scale[r, t, 0].item()) > 0.5)
                if is_valid:
                    tok_v = int(round(float(emb_np[r, t, 0])))
                    if tok_v in self.marker_to_seq:
                        prev_marker[r] = float(tok_v)
                        prev_step[r] = 0.0
                    else:
                        prev_step[r] += 1.0
                out[r, t, 0] = prev_marker[r]
                out[r, t, 1] = prev_step[r]
                v_trace_np[r, t, 0, 0] = prev_marker[r]
                v_trace_np[r, t, 0, 1] = prev_step[r]

        gdn.conv_state = mx.zeros((b, 3, 4), dtype=mx.bfloat16)
        if gdn.record_verify_trace:
            conv_in = mx.zeros((b, 3 + s, 4), dtype=mx.bfloat16)
            k_np = np.zeros((b, s, 1, 32), dtype=np.float32)
            k_np[:, :, 0, 0] = 1.0
            q_t = mx.zeros((b, s, 1, 32), dtype=mx.bfloat16)
            k_t = mx.array(k_np, dtype=mx.bfloat16)
            v_t = mx.array(v_trace_np, dtype=mx.bfloat16)
            g_t = mx.ones((b, s, 1), dtype=mx.float32)
            b_t = mx.ones((b, s, 1), dtype=mx.bfloat16)
            gdn._verify_trace = (conv_in, q_t, k_t, v_t, g_t, b_t, gdn._raw_rec_snapshot())

        new_rec = np.zeros((b, 1, 4, 32), dtype=np.float32)
        new_rec[:, 0, 0, 0] = prev_marker
        new_rec[:, 0, 1, 0] = prev_step
        gdn.rec_state = mx.array(new_rec, dtype=mx.float32)
        kv.update_and_fetch(
            mx.zeros((b, 1, s, self.cfg.head_dim), dtype=mx.bfloat16),
            mx.zeros((b, 1, s, self.cfg.head_dim), dtype=mx.bfloat16),
        )
        return mx.array(out, dtype=mx.bfloat16)

    def logits_row_for(self, marker: int, step: int) -> np.ndarray:
        seq = self.marker_to_seq.get(marker, [self.eos_id])
        nxt = seq[step] if 0 <= step < len(seq) else self.eos_id
        full_v = self.vocab_n + self.vocab_pad
        row = np.full((full_v,), -4.0, dtype=np.float32)
        # Non-trivial per-step top1/top2 margins in [0.5, 5.5]
        margin = 0.5 + float((marker * 7 + step * 3) % 11) * 0.5
        runner_up = (nxt + 1) % self.vocab_n
        row[nxt] = 6.0
        row[runner_up] = 6.0 - margin
        row[(nxt + 2) % self.vocab_n] = 6.0 - margin - 1.5
        if self.vocab_pad > 0:
            # Huge padded columns beyond vocab_n catch any missing pre-argmax slice (Guardrail 2)
            row[self.vocab_n :] = 30.0
        if self.nan_at is not None and (marker, step) == self.nan_at:
            row[(nxt + 3) % self.vocab_n] = np.nan
        return row

    def project_logits(self, hidden: mx.array) -> mx.array:
        b, s, _ = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
        h_np = np.asarray(hidden.astype(mx.float32))
        logits = np.empty((b, s, self.vocab_n + self.vocab_pad), dtype=np.float32)
        for r in range(b):
            for t in range(s):
                marker = int(round(float(h_np[r, t, 0])))
                step = int(round(float(h_np[r, t, 1])))
                logits[r, t, :] = self.logits_row_for(marker, step)
        return mx.array(logits, dtype=mx.bfloat16)


class _SimpleSelfDrafter:
    def draft(self, history_ids: list[int], *, mode: str = "self", max_k: int = 4) -> list[int]:
        n = len(history_ids)
        if n < 3:
            return []
        needle = tuple(history_ids[-2:])
        for pos in range(n - 3, -1, -1):
            if tuple(history_ids[pos : pos + 2]) == needle:
                return list(history_ids[pos + 2 : pos + 2 + max_k])
        return []


def _b1_reference_confidence(lm: _ConfStatefulLM, marker: int) -> tuple[list[int], list[float], list[float]]:
    """Compute exact B=1 GPU-scalar `(tokens, logprobs, margins)` reference excluding EOS."""
    seq = lm.marker_to_seq[marker]
    toks: list[int] = []
    lps: list[float] = []
    margins: list[float] = []
    for step in range(len(seq)):
        row_mx = mx.array(lm.logits_row_for(marker, step)[: lm.vocab_n][None, :], dtype=mx.bfloat16)
        idx_mx, st_mx = gpu_argmax_conf(row_mx)
        mx.eval(idx_mx, st_mx)  # guard: allow-eval
        tok = int(idx_mx.tolist()[0])
        if tok == lm.eos_id:
            break
        s0 = st_mx.tolist()[0]
        lp, mar = stats_to_logprob_margin(float(s0[0]), float(s0[1]), float(s0[2]))
        toks.append(tok)
        lps.append(lp)
        margins.append(mar)
    return toks, lps, margins


@pytest.mark.parametrize("use_pld", [False, True])
@pytest.mark.parametrize("vocab_pad", [0, 16])
def test_rolling_ar_and_pld_confidence_matches_b1_within_1e4_cpu(
    use_pld: bool,
    vocab_pad: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rolling AR & PLD `gpu_argmax_conf` matches B=1 <= 1e-4 on mean_logprob & min_top2_margin, with padded vocab sliced."""
    eos_id = 0
    pad_id = 1
    img_tok = 2
    vocab_sz = 128

    # Item 0 repeats [10, 11, 12] then diverges (tests both accepted AND rejected PLD drafts!)
    # Items 1..4 have varied lengths -> triggers rolling refill and tail compaction
    markers: dict[int, list[int]] = {
        90: [10, 11, 12, 10, 11, 12, 10, 11, 19, 20, 21, 22, eos_id],
        91: [14, 15, eos_id],
        92: [16, 17, 18, 16, 17, 18, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, eos_id],
        93: [40, 41, 42, 43, 44, 45, 46, eos_id],
        94: [50, 51, 52, 50, 51, 52, 50, 51, 52, 55, eos_id],
    }
    prompts = [[3, 4, 90], [91], [5, 6, 7, 92], [8, 93], [9, 10, 94]]

    import fast_qwen3.multimodal_rolling as mr

    conf_calls = 0
    nan_calls = 0
    orig_conf = mr.gpu_argmax_conf
    orig_nan = mr.gpu_argmax_nan

    def _spy_conf(x: mx.array):
        nonlocal conf_calls
        conf_calls += 1
        assert int(x.shape[-1]) == vocab_sz
        return orig_conf(x)

    def _spy_nan(x: mx.array):
        nonlocal nan_calls
        nan_calls += 1
        return orig_nan(x)

    monkeypatch.setattr(mr, "gpu_argmax_conf", _spy_conf)
    monkeypatch.setattr(mr, "gpu_argmax_nan", _spy_nan)

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        lm = _ConfStatefulLM(markers, vocab_size=vocab_sz, vocab_pad=vocab_pad, eos_id=eos_id)
        drafters = [_SimpleSelfDrafter() for _ in prompts] if use_pld else None
        spec_modes = ["self"] * len(prompts) if use_pld else None

        res, st = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=object(),
            images_per_item=[None] * len(prompts),
            prompt_builder=lambda i, _vc: (prompts[i], []),
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            drafters=drafters,
            spec_modes=spec_modes,
            draft_k=4,
            use_pld=use_pld,
            max_tokens=64,
            batch_size=8,
            rolling_max_batch_size=3,
            kv_step=64,
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
            collect_telemetry=True,
        )

        assert conf_calls > 0 and nan_calls == 0
        assert st["replacements"] == 2
        if use_pld:
            assert st["accepted_draft_tokens"] > 0

        for idx, marker in enumerate((90, 91, 92, 93, 94)):
            ref_toks, ref_lps, ref_margins = _b1_reference_confidence(lm, marker)
            assert res[idx].generated_ids == ref_toks
            assert res[idx].telemetry is not None
            assert len(res[idx].telemetry) == len(ref_toks)

            got_lps = [float(s["logprob"]) for s in res[idx].telemetry]
            got_probs = [float(s["prob"]) for s in res[idx].telemetry]
            got_margins = [float(s["margin"]) for s in res[idx].telemetry]

            ref_sum = summarize_logprob_confidence(ref_lps, margins=ref_margins)
            got_sum = summarize_logprob_confidence(got_lps, probs=got_probs, margins=got_margins)

            assert got_sum.n_tokens == ref_sum.n_tokens
            assert got_sum.mean_logprob == pytest.approx(ref_sum.mean_logprob, abs=1e-4)
            assert got_sum.mean_prob == pytest.approx(ref_sum.mean_prob, abs=1e-4)
            assert got_sum.min_window_logprob == pytest.approx(ref_sum.min_window_logprob, abs=1e-4)
            assert got_sum.mean_margin == pytest.approx(ref_sum.mean_margin, abs=1e-4)
            assert got_sum.min_window_margin == pytest.approx(ref_sum.min_window_margin, abs=1e-4)
            assert min(got_margins) == pytest.approx(min(ref_margins), abs=1e-4)
    finally:
        mx.set_default_device(prev_dev)


def test_rolling_confidence_nan_fallback_parity_cpu() -> None:
    """A NaN logit entry falls back cleanly without breaking telemetry alignment or sibling confidence."""
    eos_id = 0
    pad_id = 1
    img_tok = 2
    vocab_sz = 64
    markers = {
        60: [10, 11, 12, 13, eos_id],
        61: [20, 21, 22, eos_id],
    }
    prompts = [[3, 60], [4, 61]]

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        lm = _ConfStatefulLM(markers, vocab_size=vocab_sz, eos_id=eos_id, nan_at=(60, 2))
        res, _ = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=object(),
            images_per_item=[None, None],
            prompt_builder=lambda i, _vc: (prompts[i], []),
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            use_pld=False,
            max_tokens=32,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=32,
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
            collect_telemetry=True,
        )
        assert res[0].telemetry is not None and len(res[0].telemetry) == len(res[0].generated_ids)
        assert res[1].telemetry is not None and len(res[1].telemetry) == 3
        ref_toks, ref_lps, ref_margins = _b1_reference_confidence(lm, 61)
        assert res[1].generated_ids == ref_toks
        got_lps = [float(s["logprob"]) for s in res[1].telemetry]
        got_margins = [float(s["margin"]) for s in res[1].telemetry]
        assert np.allclose(got_lps, ref_lps, atol=1e-4)
        assert np.allclose(got_margins, ref_margins, atol=1e-4)
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("use_pld", [False, True])
def test_rolling_confidence_with_ocr4_loop_eviction_and_refill_cpu(use_pld: bool) -> None:
    """Telemetry survives OCR-4 loop eviction, compaction, and rolling refill with zero cross-slot contamination."""
    eos_id = 0
    pad_id = 1
    img_tok = 2
    vocab_sz = 128

    markers = {
        80: [30] * 400,  # looping runaway
        81: [10, 11, 12, 13, 14, 15, 16, 17, 18, eos_id],  # healthy sibling
        82: [20, 21, 22, 20, 21, 22, 25, 26, eos_id],  # queued refill item
    }
    prompts = [[3, 80], [4, 81], [5, 6, 82]]

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        lm = _ConfStatefulLM(markers, vocab_size=vocab_sz, eos_id=eos_id)
        res, st = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=object(),
            images_per_item=[None, None, None],
            prompt_builder=lambda i, _vc: (prompts[i], []),
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            drafters=[_SimpleSelfDrafter() for _ in prompts] if use_pld else None,
            spec_modes=["self"] * len(prompts) if use_pld else None,
            draft_k=4,
            use_pld=use_pld,
            max_tokens=512,
            batch_size=4,
            rolling_max_batch_size=2,
            kv_step=64,
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
            collect_telemetry=True,
            detect_loops=True,
            loop_check_interval=64,
        )
        assert st["loop_evictions"] == 1
        assert st["replacements"] == 1
        assert res[0].finish_reason == "loop" and len(res[0].generated_ids) <= 256
        assert res[0].telemetry is not None and len(res[0].telemetry) == len(res[0].generated_ids)

        for idx, marker in ((1, 81), (2, 82)):
            ref_toks, ref_lps, ref_margins = _b1_reference_confidence(lm, marker)
            assert res[idx].generated_ids == ref_toks
            assert res[idx].telemetry is not None and len(res[idx].telemetry) == len(ref_toks)
            got_lps = [float(s["logprob"]) for s in res[idx].telemetry]
            got_margins = [float(s["margin"]) for s in res[idx].telemetry]
            assert np.mean(got_lps) == pytest.approx(np.mean(ref_lps), abs=1e-4)
            assert min(got_margins) == pytest.approx(min(ref_margins), abs=1e-4)
    finally:
        mx.set_default_device(prev_dev)


def test_static_wave_batched_confidence_gpu_fastpath_and_cpu_fallback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Static-wave `batched_multimodal_generate` uses `gpu_argmax_conf` when greedy, includes margin on CPU fallback, and skips EOS."""
    eos_id = 0
    pad_id = 1
    img_tok = 2
    vocab_sz = 128
    markers = {
        70: [10, 11, 12, 13, 14, eos_id],
        71: [20, 21, 22, eos_id],
    }
    prompts = [[3, 70], [4, 71]]

    import fast_qwen3.multimodal_batch as mb

    gpu_conf_calls = 0
    cpu_tel_calls = 0
    orig_gpu_conf = mb.gpu_argmax_conf
    orig_cpu_tel = mb.compute_step_telemetry

    def _spy_gpu_conf(x: mx.array):
        nonlocal gpu_conf_calls
        gpu_conf_calls += 1
        return orig_gpu_conf(x)

    def _spy_cpu_tel(logits_1d: np.ndarray, chosen_idx: int):
        nonlocal cpu_tel_calls
        cpu_tel_calls += 1
        return orig_cpu_tel(logits_1d, chosen_idx)

    monkeypatch.setattr(mb, "gpu_argmax_conf", _spy_gpu_conf)
    monkeypatch.setattr(mb, "compute_step_telemetry", _spy_cpu_tel)

    class _Tok:
        vocab_size = vocab_sz

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        lm = _ConfStatefulLM(markers, vocab_size=vocab_sz, vocab_pad=8, eos_id=eos_id)
        # 1. Greedy static-wave -> uses GPU argmax_conf fast path, zero compute_step_telemetry, excludes EOS
        res_g, _ = batched_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=_Tok(),
            images_per_item=[None, None],
            prompt_builder=lambda i, _vc: (prompts[i], []),
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            old_to_new=None,
            grammars=[None, None],
            rolling=False,
            max_tokens=32,
            temperature=0.0,
            collect_telemetry=True,
            batch_size=2,
            kv_step=32,
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
        )
        assert gpu_conf_calls > 0 and cpu_tel_calls == 0
        for idx, marker in ((0, 70), (1, 71)):
            ref_toks, ref_lps, ref_margins = _b1_reference_confidence(lm, marker)
            assert res_g[idx].generated_ids == ref_toks
            assert res_g[idx].telemetry is not None and len(res_g[idx].telemetry) == len(ref_toks)
            assert np.mean([s["logprob"] for s in res_g[idx].telemetry]) == pytest.approx(np.mean(ref_lps), abs=1e-4)
            assert min(s["margin"] for s in res_g[idx].telemetry) == pytest.approx(min(ref_margins), abs=1e-4)

        # 2. Non-greedy static-wave -> CPU fallback populates logprob/prob/margin/entropy and excludes EOS
        res_s, _ = batched_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=_Tok(),
            images_per_item=[None, None],
            prompt_builder=lambda i, _vc: (prompts[i], []),
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            old_to_new=None,
            grammars=[None, None],
            rolling=False,
            max_tokens=12,
            temperature=0.5,
            slot_seeds=[11, 22],
            collect_telemetry=True,
            batch_size=2,
            kv_step=32,
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
        )
        assert cpu_tel_calls > 0
        for r in res_s:
            assert r.telemetry is not None and len(r.telemetry) == len(r.generated_ids)
            if r.telemetry:
                assert {"logprob", "prob", "margin", "entropy"} <= set(r.telemetry[0].keys())
    finally:
        mx.set_default_device(prev_dev)


def test_ovis_ocr_images_rolling_confidence_b1_parity_and_modes_cpu(tmp_path: Path) -> None:
    """End-to-end `FastOvisOCREngine.ocr_images` emits B=1-matched `logprob_confidence` in rolling mode (`auto`/`on`/`off`)."""
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    tok_dir = _write_tiny_tokenizer(tmp_path / "tok")
    ftok = FastQwen3Tokenizer(tok_dir)
    img_tok = int(ftok.backend_tokenizer.token_to_id("<|image_pad|>"))
    seq_a = ftok.encode("Hello world!", add_special_tokens=False) + [ftok.eos_token_id]
    seq_b = ftok.encode("Hello table row!", add_special_tokens=False) + [ftok.eos_token_id]

    class _DummyVision:
        spatial_merge_size = 2

        def __call__(self, _px: mx.array, grids: list[tuple[int, int, int]]) -> mx.array:
            n_tok = sum((t * h * w) // 4 for t, h, w in grids)
            return mx.zeros((n_tok, 8), dtype=mx.bfloat16)

    class _PerPromptLM(_ConfStatefulLM):
        """Identifies page A vs B from prompt length parity and emits exact logit profiles."""

        def forward_hidden(
            self,
            input_ids: mx.array | None = None,
            cache: Any = None,
            *,
            inputs_embeds: mx.array | None = None,
            valid_token_scale: mx.array | None = None,
            **_kw: Any,
        ) -> mx.array:
            emb = self.embed_tokens(input_ids) if input_ids is not None else inputs_embeds
            assert emb is not None
            b, s, h = int(emb.shape[0]), int(emb.shape[1]), int(emb.shape[2])
            gdn, kv = cache[0], cache[1]
            if gdn.rec_state is None:
                # Prefill: distinguish page A (even prompt len) vs page B (odd prompt len)
                marker_val = 10.0 if (s % 2 == 0) else 11.0
                prev_marker = np.full((b,), marker_val, dtype=np.float32)
                prev_step = np.zeros((b,), dtype=np.float32)
            else:
                st_np = np.asarray(gdn.rec_state.astype(mx.float32))
                prev_marker = st_np[:, 0, 0, 0].copy()
                prev_step = st_np[:, 0, 1, 0].copy()
                for r in range(b):
                    for t in range(s):
                        ok = True if valid_token_scale is None else (float(valid_token_scale[r, t, 0].item()) > 0.5)
                        if ok:
                            prev_step[r] += 1.0
            out = np.zeros((b, s, h), dtype=np.float32)
            for r in range(b):
                for t in range(s):
                    out[r, t, 0] = prev_marker[r]
                    out[r, t, 1] = prev_step[r] - (s - 1 - t) if s > 1 and gdn.rec_state is not None else prev_step[r]
            gdn.conv_state = mx.zeros((b, 3, 4), dtype=mx.bfloat16)
            nr = np.zeros((b, 1, 4, 32), dtype=np.float32)
            nr[:, 0, 0, 0] = prev_marker
            nr[:, 0, 1, 0] = prev_step
            gdn.rec_state = mx.array(nr, dtype=mx.float32)
            kv.update_and_fetch(
                mx.zeros((b, 1, s, self.cfg.head_dim), dtype=mx.bfloat16),
                mx.zeros((b, 1, s, self.cfg.head_dim), dtype=mx.bfloat16),
            )
            return mx.array(out, dtype=mx.bfloat16)

    lm = _PerPromptLM({10: seq_a, 11: seq_b}, vocab_size=ftok.vocab_size, eos_id=ftok.eos_token_id)

    eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
    eng.model_dir = tok_dir
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [1, 1, 1]}}}
    eng.output_format = "raw"
    eng.table_mode = "gfm"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = False
    eng.deskew = "off"
    eng.speculative = "off"
    eng.draft_k = 4
    eng.prefill_chunk_size = 512
    eng.max_tokens = 32
    eng.loop_breaker = False
    eng.auto_loop_recover = False
    eng.strip_headers_footers = False
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.kv_i8 = "bf16"
    eng.gdn_state_mode = "fp32"
    eng.drop_white_patches = False
    eng.collect_logprob_confidence = "auto"
    eng._confidence_worker = None
    eng.vocab_remap = None
    eng.image_token_id = img_tok
    eng.tokenizer = ftok
    eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    eng._new_to_old_mx = None
    eng._old_to_new = None
    eng._vision_prepass = None
    eng.vision_model = _DummyVision()  # type: ignore[assignment]
    eng.lm = lm  # type: ignore[assignment]

    im = Image.new("RGB", (64, 64), "white")
    # Pick two prompts with distinct length parity (even vs odd)
    p_even = "Prompt A"
    p_odd = "Prompt B!"
    if len(eng._build_prompt_ids(4, p_even)) % 2 != 0:
        p_even += "!"
    if len(eng._build_prompt_ids(4, p_odd)) % 2 != 1:
        p_odd += "!"

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        b1_a = eng.ocr_image(im, prompt=p_even, collect_logprob_confidence="on")
        b1_b = eng.ocr_image(im, prompt=p_odd, collect_logprob_confidence="on")

        # 1. Default "auto" stays in rolling mode and matches B=1 logprob_confidence <= 1e-4
        outs_auto = eng.ocr_images([im, im], prompts=[p_even, p_odd], batch_size=2)
        assert outs_auto[0].metadata["wave_stats"]["rolling"] is True
        for got, ref in zip(outs_auto, (b1_a, b1_b)):
            assert got.text == ref.text
            gc = got.metadata["logprob_confidence"]
            rc = ref.metadata["logprob_confidence"]
            assert gc["n_tokens"] == rc["n_tokens"]
            assert gc["mean_logprob"] == pytest.approx(rc["mean_logprob"], abs=1e-4)
            assert gc["mean_prob"] == pytest.approx(rc["mean_prob"], abs=1e-4)
            assert gc["min_window_logprob"] == pytest.approx(rc["min_window_logprob"], abs=1e-4)
            assert gc["mean_margin"] == pytest.approx(rc["mean_margin"], abs=1e-4)
            assert gc["min_window_margin"] == pytest.approx(rc["min_window_margin"], abs=1e-4)
            assert gc["low_margin_frac"] == pytest.approx(rc["low_margin_frac"], abs=1e-4)
            assert "mean_entropy" not in gc

        # 2. Explicit "on" also stays in rolling mode with identical confidence
        outs_on = eng.ocr_images([im, im], prompts=[p_even, p_odd], batch_size=2, collect_logprob_confidence="on")
        assert outs_on[0].metadata["wave_stats"]["rolling"] is True
        assert outs_on[0].metadata["logprob_confidence"] == outs_auto[0].metadata["logprob_confidence"]
        assert outs_on[1].metadata["logprob_confidence"] == outs_auto[1].metadata["logprob_confidence"]

        # 3. Explicit "off" stays in rolling mode and omits logprob_confidence
        outs_off = eng.ocr_images([im, im], prompts=[p_even, p_odd], batch_size=2, collect_logprob_confidence="off")
        assert outs_off[0].metadata["wave_stats"]["rolling"] is True
        assert "logprob_confidence" not in outs_off[0].metadata
        assert "logprob_confidence" not in outs_off[1].metadata

        # 4. Non-greedy temperature > 0: "auto" skips CPU softmax telemetry; "on" enables it with margin + entropy
        outs_t_auto = eng.ocr_images([im, im], prompts=[p_even, p_odd], batch_size=2, temperature=0.5)
        assert "logprob_confidence" not in outs_t_auto[0].metadata
        outs_t_on = eng.ocr_images(
            [im, im],
            prompts=[p_even, p_odd],
            batch_size=2,
            temperature=0.5,
            collect_logprob_confidence="on",
        )
        assert "logprob_confidence" in outs_t_on[0].metadata
        assert "mean_margin" in outs_t_on[0].metadata["logprob_confidence"]
        assert "mean_entropy" in outs_t_on[0].metadata["logprob_confidence"]
    finally:
        mx.set_default_device(prev_dev)
        eng.close()
