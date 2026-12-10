"""CPU tests for OCR-4 in-decode per-slot loop detection, early eviction, refill, and Ovis retry handoff."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image
import pytest

from fast_ocr.ovis_engine import FastOvisOCREngine
from fast_ocr.types import OCRBox, OCRLine, OCRResult, OCRTimings, PageAnalysis
from fast_qwen3.model import DeltaSlotCache, GrowingKVCache
from fast_qwen3.multimodal_batch import BatchedMMItemResult, batched_multimodal_generate
from fast_qwen3.multimodal_rolling import rolling_multimodal_generate
from fast_shared.grammar import detect_catastrophic_token_loop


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
    for tok_s in ("Hello", "Ġworld", "!", "<td>", "</td>", "0.00", "---", "Ġloop", "row"):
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


class _StatefulSeqLM:
    """Deterministic CPU mock LM emitting exact per-marker token sequences with real DeltaSlotCache + GrowingKVCache."""

    def __init__(
        self,
        marker_to_seq: dict[int, list[int]],
        *,
        vocab_size: int = 512,
        eos_id: int = 0,
        kv_mode: str = "bf16",
        gdn_mode: str = "fp32",
    ) -> None:
        self.cfg = _MockCfg()
        self.vocab_n = int(vocab_size)
        self.vocab_remap = None
        self.marker_to_seq = marker_to_seq
        self.eos_id = int(eos_id)
        self.kv_mode = kv_mode
        self.gdn_mode = gdn_mode
        self.kv_offsets_seen: list[int] = []

    def make_cache(
        self,
        *,
        kv_step: int = 64,
        kv_i8: Any = "bf16",
        gdn_state_mode: str = "fp32",
        batch_size: int = 1,
    ) -> list[Any]:
        eff_kv = self.kv_mode if self.kv_mode else kv_i8
        eff_gdn = self.gdn_mode if self.gdn_mode else gdn_state_mode
        return [DeltaSlotCache(state_mode=eff_gdn), GrowingKVCache(step=kv_step, kv_i8=eff_kv)]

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
        self.kv_offsets_seen.append(int(kv.offset))
        return mx.array(out, dtype=mx.bfloat16)

    def project_logits(self, hidden: mx.array) -> mx.array:
        b, s, _ = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
        h_np = np.asarray(hidden.astype(mx.float32))
        logits = np.full((b, s, self.vocab_n), -20.0, dtype=np.float32)
        for r in range(b):
            for t in range(s):
                marker = int(round(float(h_np[r, t, 0])))
                step = int(round(float(h_np[r, t, 1])))
                seq = self.marker_to_seq.get(marker, [self.eos_id])
                nxt = seq[step] if 0 <= step < len(seq) else self.eos_id
                logits[r, t, nxt] = 20.0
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


class _MapTok:
    def __init__(self, vocab_size: int, mapping: dict[int, str]) -> None:
        self.vocab_size = vocab_size
        self._mapping = mapping

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return "".join(self._mapping.get(int(t), f"t{int(t)}") for t in ids)


def test_detect_catastrophic_token_loop_separator_and_table_guardrails_cpu() -> None:
    """Verify repeated table cells and Markdown dividers (<40x) are spared while real/whitespace/stuck loops fire."""
    tok_map = {
        10: "<td>",
        11: "0.00",
        12: "</td>",
        13: "-",
        14: "---",
        15: "=",
        16: "_",
        17: ". ",
        18: " ",
        19: "\n",
        20: " 2007",
        21: "---a",
        22: "|",
        23: "<tr>",
        24: "</tr>",
    }
    dec = lambda ids: "".join(tok_map.get(int(t), f"v{int(t)}") for t in ids)

    # Legitimate repeated table cells and separator rules (< 40 repeats) are NOT evicted
    assert detect_catastrophic_token_loop([10, 11, 12] * 20, decode_fn=dec) is None
    assert detect_catastrophic_token_loop([13] * 24, decode_fn=dec) is None
    assert detect_catastrophic_token_loop([14] * 24, decode_fn=dec) is None
    assert detect_catastrophic_token_loop([15] * 20, decode_fn=dec) is None
    assert detect_catastrophic_token_loop([16] * 20, decode_fn=dec) is None
    assert detect_catastrophic_token_loop([17] * 25, decode_fn=dec) is None
    assert detect_catastrophic_token_loop([22, 14] * 20, decode_fn=dec) is None

    # Dense realistic HTML table with repeated <td>0.00</td> cells and varying row headers
    dense_html = [
        tok
        for row in range(18)
        for tok in (23, 10, 300 + row, 12, 10, 11, 12, 10, 11, 12, 10, 11, 12, 24)
    ]
    assert detect_catastrophic_token_loop(dense_html, decode_fn=dec) is None

    # Stuck separator / table loops (>= 40 repeats) STILL fire
    assert detect_catastrophic_token_loop([13] * 40, decode_fn=dec) == (1, 40)
    assert detect_catastrophic_token_loop([14] * 40, decode_fn=dec) == (1, 40)
    assert detect_catastrophic_token_loop([10, 11, 12] * 40, decode_fn=dec) == (3, 40)

    # Pure whitespace and non-separator loops STILL fire immediately at 16 repeats
    assert detect_catastrophic_token_loop([18] * 16, decode_fn=dec) == (1, 16)
    assert detect_catastrophic_token_loop([19] * 16, decode_fn=dec) == (1, 16)
    assert detect_catastrophic_token_loop([20] * 16, decode_fn=dec) == (1, 16)
    assert detect_catastrophic_token_loop([21] * 16, decode_fn=dec) == (1, 16)


def test_detect_catastrophic_token_loop_incrementing_clauses_and_long_tail_cpu() -> None:
    """Catch incrementing numbered-clause loops (fs-kjnd) without false-flagging diverse numbered lists."""
    # Build a token mapping where each numbered GDPR-like clause is ~22 tokens with incrementing numbers.
    vocab: dict[int, str] = {
        1: "\n",
        2: ". ",
        3: "The",
        4: " processing",
        5: " of",
        6: " personal",
        7: " data",
        8: " shall",
        9: " be",
        10: " subject",
        11: " to",
        12: " the",
        13: " rights",
        14: " of",
        15: " the",
        16: " data",
        17: " subjects",
        18: ".",
        19: " right",
        20: " subject",
    }
    for n in range(1, 30):
        vocab[100 + n] = str(n)
    dec = lambda ids: "".join(vocab.get(int(t), f" w{int(t)}") for t in ids)

    # 1. Alternating singular/plural incrementing clause loop (`1. ... 12. ...`, 264 tokens):
    #    128-token tail sits near the 0.60 boundary, while 256-token tail + digit-normalized line check catch it cleanly.
    inc_loop: list[int] = []
    for k in range(1, 13):
        if k % 3 == 0:
            body = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 19, 14, 15, 16, 20, 18, 1]
        else:
            body = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 1]
        inc_loop.extend([100 + k, 2] + body)
    assert detect_catastrophic_token_loop(inc_loop, decode_fn=dec) == (0, len(inc_loop))

    # 2. Longer incrementing clause with two changing numbers per line (rep4 in [0.30, 0.60), caught by line normalizer):
    long_vocab = dict(vocab)
    for n in range(1, 30):
        long_vocab[200 + n] = f" {100 + n}"
        long_vocab[300 + n] = f" {200 + n}"
    long_dec = lambda ids: "".join(long_vocab.get(int(t), f" tok{int(t)}") for t in ids)
    dual_num_loop: list[int] = []
    for k in range(1, 9):
        dual_num_loop.extend(
            [100 + k, 2, 3, 4, 200 + k, 5, 6, 7, 8, 9, 10, 300 + k, 11, 12, 13, 14, 15, 16, 17, 18, 1]
        )
    # Pad prefix so total >= 192 tokens
    dual_num_seq = list(range(500, 560)) + dual_num_loop
    assert detect_catastrophic_token_loop(dual_num_seq, decode_fn=long_dec) == (0, len(dual_num_seq))

    # 3. Legitimate numbered list with diverse body text must NEVER false-trigger:
    diverse_vocab = dict(vocab)
    diverse_lines: list[int] = []
    tid = 600
    for k in range(1, 15):
        diverse_lines.extend([100 + k, 2])
        for _ in range(16):
            diverse_vocab[tid] = f" uniqueWord{tid}"
            diverse_lines.append(tid)
            tid += 1
        diverse_lines.append(1)
    diverse_dec = lambda ids: "".join(diverse_vocab.get(int(t), "") for t in ids)
    assert detect_catastrophic_token_loop(diverse_lines, decode_fn=diverse_dec) is None


@pytest.mark.parametrize("use_pld", [False, True])
@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_rolling_multimodal_loop_eviction_refill_and_sibling_parity_cpu(
    use_pld: bool,
    kv_mode: str,
) -> None:
    """Looping slots evict <= 256 tokens across AR and PLD, refill queued pages, and keep healthy siblings bit-identical."""
    eos_id = 0
    pad_id = 1
    img_tok = 2
    vocab_sz = 512

    tok_map = {
        30: "<td>",
        31: "0.00",
        32: "</td>",
        33: "---",
        40: " 2007",
    }
    tok = _MapTok(vocab_sz, tok_map)

    healthy_1 = list(range(100, 175)) + [eos_id]
    healthy_3 = [50, 51, 52, 50, 51, 52, 53, 54, 55, 56, 57, 58, eos_id]
    # Legitimate repetitive table cells + horizontal rule (must NOT be falsely evicted)
    healthy_table_sep = [30, 31, 32] * 18 + [33] * 18 + list(range(180, 200)) + [eos_id]

    loop_p1 = [40] * 1200
    loop_p12 = list(range(220, 240)) + (list(range(60, 72)) * 100)
    drifting_loop = [t for k in range(80) for t in ([350 + (k % 60)] + list(range(75, 90)))]

    markers = {
        240: loop_p1,
        241: healthy_1,
        242: loop_p12,
        243: healthy_3,
        244: drifting_loop,
        245: healthy_table_sep,
    }
    prompts = [
        [3, 4, 240],
        [5, 241],
        [6, 7, 8, 242],
        [9, 243],
        [10, 11, 244],
        [12, 13, 14, 245],
    ]

    def _pb(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
        return prompts[idx], []

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        lm = _StatefulSeqLM(markers, vocab_size=vocab_sz, eos_id=eos_id, kv_mode=kv_mode, gdn_mode="fp32")
        drafters = [_SimpleSelfDrafter() for _ in prompts] if use_pld else None
        spec_modes = ["self"] * len(prompts) if use_pld else None

        res, st = rolling_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=tok,
            images_per_item=[None] * len(prompts),
            prompt_builder=_pb,
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            drafters=drafters,
            spec_modes=spec_modes,
            draft_k=4,
            use_pld=use_pld,
            max_tokens=1024,
            batch_size=8,
            rolling_max_batch_size=3,
            kv_step=64,
            kv_i8_resolver=kv_mode,
            gdn_state_mode="fp32",
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
            detect_loops=True,
            loop_check_interval=64,
        )

        # Looping items (0, 2, 4) all evicted <= 256 tokens
        for idx in (0, 2, 4):
            assert res[idx].finish_reason == "loop"
            assert res[idx].evicted_loop is not None
            assert res[idx].hit_eos is False
            assert res[idx].hit_max_tokens is False
            assert len(res[idx].generated_ids) <= 256

        # Healthy items (1, 3, 5) bit-identical with 0 diffs and zero false evictions
        assert res[1].generated_ids == healthy_1[:-1]
        assert res[3].generated_ids == healthy_3[:-1]
        assert res[5].generated_ids == healthy_table_sep[:-1]
        for idx in (1, 3, 5):
            assert res[idx].hit_eos is True
            assert res[idx].hit_max_tokens is False
            assert res[idx].evicted_loop is None
            assert res[idx].finish_reason == "stop"

        assert st["loop_evictions"] == 3
        assert st["replacements"] >= 3
        assert st["total_decode_steps"] < 512
        if use_pld:
            assert st["accepted_draft_tokens"] > 0
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("use_pld", [False, True])
@pytest.mark.parametrize("kv_mode", ["bf16", "q4_quarot"])
def test_rolling_all_slots_evict_same_step_kv_rewind_and_b1_pool_cpu(
    use_pld: bool,
    kv_mode: str,
) -> None:
    """Guardrail 4-A: simultaneous all-slot eviction (`new_max_kv == 0`), KV watermark reclaim, and `B=1` pool eviction."""
    eos_id = 0
    pad_id = 1
    img_tok = 2
    vocab_sz = 256
    tok = _MapTok(vocab_sz, {40: " loop"})

    # Case 1: All 2 active slots evict on the exact same step (`new_max_kv == 0`)
    markers_same = {200: [40] * 1000, 201: [40] * 1000}
    prompts_same = [[3, 4, 5, 200], [6, 7, 8, 201]]

    # Case 2: Long-prompt looping slot + short-prompt healthy sibling (`B=2`, no compaction) reclaims KV watermark
    healthy_long = list(range(50, 150)) + [eos_id]
    markers_wm = {210: [40] * 1000, 211: healthy_long}
    prompts_wm = [[3] * 120 + [210], [4, 5, 211]]

    # Case 3: Single-item (`B=1`) pool eviction
    markers_b1 = {220: [40] * 1000}
    prompts_b1 = [[3, 4, 220]]

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. Simultaneous all-slot eviction
        lm1 = _StatefulSeqLM(markers_same, vocab_size=vocab_sz, eos_id=eos_id, kv_mode=kv_mode, gdn_mode="int8_blk32")
        res1, st1 = rolling_multimodal_generate(
            lm=lm1,
            vision_model=None,
            tokenizer=tok,
            images_per_item=[None, None],
            prompt_builder=lambda i, _vc: (prompts_same[i], []),
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            drafters=[_SimpleSelfDrafter(), _SimpleSelfDrafter()] if use_pld else None,
            spec_modes=["self", "self"] if use_pld else None,
            draft_k=4,
            use_pld=use_pld,
            max_tokens=1024,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=64,
            kv_i8_resolver=kv_mode,
            gdn_state_mode="int8_blk32",
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
            detect_loops=True,
            loop_check_interval=64,
        )
        assert st1["loop_evictions"] == 2
        assert all(r.finish_reason == "loop" and len(r.generated_ids) <= 256 for r in res1)

        # 2. KV watermark reclaim after slot 0 (prompt len 121) evicts while slot 1 (prompt len 3) continues
        lm2 = _StatefulSeqLM(markers_wm, vocab_size=vocab_sz, eos_id=eos_id, kv_mode=kv_mode, gdn_mode="fp32")
        res2, st2 = rolling_multimodal_generate(
            lm=lm2,
            vision_model=None,
            tokenizer=tok,
            images_per_item=[None, None],
            prompt_builder=lambda i, _vc: (prompts_wm[i], []),
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            drafters=[_SimpleSelfDrafter(), _SimpleSelfDrafter()] if use_pld else None,
            spec_modes=["self", "self"] if use_pld else None,
            draft_k=4,
            use_pld=use_pld,
            max_tokens=1024,
            batch_size=2,
            rolling_max_batch_size=2,
            kv_step=64,
            kv_i8_resolver=kv_mode,
            gdn_state_mode="fp32",
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
            sort_shortest_first=False,
            detect_loops=True,
            loop_check_interval=64,
        )
        assert res2[0].finish_reason == "loop" and len(res2[0].generated_ids) <= 256
        assert res2[1].finish_reason == "stop" and res2[1].generated_ids == healthy_long[:-1]
        assert st2["loop_evictions"] == 1
        # Final KV offset reflects only the healthy short-prompt slot (~103), not the evicted 121+64 slot
        assert lm2.kv_offsets_seen[-1] <= len(prompts_wm[1]) + len(healthy_long) + 4

        # 3. B=1 pool eviction
        lm3 = _StatefulSeqLM(markers_b1, vocab_size=vocab_sz, eos_id=eos_id, kv_mode=kv_mode, gdn_mode="fp32")
        res3, st3 = rolling_multimodal_generate(
            lm=lm3,
            vision_model=None,
            tokenizer=tok,
            images_per_item=[None],
            prompt_builder=lambda i, _vc: (prompts_b1[i], []),
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            drafters=[_SimpleSelfDrafter()] if use_pld else None,
            spec_modes=["self"] if use_pld else None,
            draft_k=4,
            use_pld=use_pld,
            max_tokens=1024,
            batch_size=1,
            rolling_max_batch_size=1,
            kv_step=64,
            kv_i8_resolver=kv_mode,
            gdn_state_mode="fp32",
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
            detect_loops=True,
            loop_check_interval=64,
        )
        assert st3["loop_evictions"] == 1
        assert res3[0].finish_reason == "loop" and len(res3[0].generated_ids) <= 256
    finally:
        mx.set_default_device(prev_dev)


def test_static_wave_batched_multimodal_loop_eviction_and_sibling_parity_cpu() -> None:
    """Static-wave `batched_multimodal_generate(rolling=False)` evicts looping slots <= 256 toks and compacts."""
    eos_id = 0
    pad_id = 1
    img_tok = 2
    vocab_sz = 256
    tok = _MapTok(vocab_sz, {40: " stuck"})

    healthy_a = list(range(60, 140)) + [eos_id]
    healthy_b = list(range(140, 170)) + [eos_id]
    markers = {
        200: [40] * 1000,
        201: healthy_a,
        202: list(range(10, 22)) * 100,
        203: healthy_b,
    }
    prompts = [[3, 200], [4, 201], [5, 202], [6, 203]]

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        lm = _StatefulSeqLM(markers, vocab_size=vocab_sz, eos_id=eos_id, kv_mode="bf16", gdn_mode="fp32")
        res, st = batched_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=tok,
            images_per_item=[None] * 4,
            prompt_builder=lambda i, _vc: (prompts[i], []),
            image_token_id=img_tok,
            new_to_old=np.arange(vocab_sz, dtype=np.int32),
            old_to_new=None,
            grammars=[None] * 4,
            rolling=False,
            max_tokens=1024,
            batch_size=4,
            kv_step=64,
            compact_active=True,
            stop_ids=frozenset({eos_id}),
            pad_token_id=pad_id,
            detect_loops=True,
            loop_check_interval=64,
        )
        assert st["loop_evictions"] == 2
        assert st["compactions"] >= 1
        assert res[0].finish_reason == "loop" and res[0].evicted_loop is not None and len(res[0].generated_ids) <= 256
        assert res[2].finish_reason == "loop" and res[2].evicted_loop is not None and len(res[2].generated_ids) <= 256
        assert res[1].finish_reason == "stop" and res[1].generated_ids == healthy_a[:-1]
        assert res[3].finish_reason == "stop" and res[3].generated_ids == healthy_b[:-1]
    finally:
        mx.set_default_device(prev_dev)


def test_ovis_ocr_images_rolling_loop_handoff_and_guardrail_4b_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `ocr_images` forwards `detect_loops`, avoids redundant rescans, triggers retries, and preserves `loop` finish."""
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    tok_dir = _write_tiny_tokenizer(tmp_path / "tok")
    ftok = FastQwen3Tokenizer(tok_dir)

    stub = FastOvisOCREngine.__new__(FastOvisOCREngine)
    stub.model_dir = tok_dir
    stub.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [1, 1, 2]}}}
    stub.output_format = "markdown"
    stub.table_mode = "gfm"
    stub.strict_markdown_grammar = False
    stub.zoom_recover = False
    stub.crop_margins = True
    stub.crop_pad_px = 0
    stub.auto_orient = True
    stub.adaptive_resolution = False
    stub.deskew = "off"
    stub.speculative = "off"
    stub.draft_k = 4
    stub.prefill_chunk_size = 512
    stub.max_tokens = 1024
    stub.loop_breaker = False
    stub.auto_loop_recover = True
    stub.strip_headers_footers = False
    stub.normalize_faded_scans = False
    stub.continue_on_truncation = False
    stub.kv_i8 = "bf16"
    stub.gdn_state_mode = "fp32"
    stub.drop_white_patches = False
    stub.collect_logprob_confidence = "auto"
    stub._confidence_worker = None
    stub.vocab_remap = None
    stub.image_token_id = 5
    stub.tokenizer = ftok
    stub._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    stub._new_to_old_mx = None
    stub._old_to_new = None
    stub._vision_prepass = None
    stub.vision_model = object()  # type: ignore[assignment]
    stub.lm = type("LM", (), {"vocab_n": ftok.vocab_size, "cfg": type("Cfg", (), {"head_dim": 256})()})()  # type: ignore[assignment]

    hello_ids = ftok.encode("Hello world!", add_special_tokens=False)
    loop_tok = ftok.encode(" loop", add_special_tokens=False)[0]
    seen_detect_loops: list[Any] = []
    seen_intervals: list[Any] = []
    posthoc_calls: list[int] = []

    import fast_ocr.ovis_engine as oe

    orig_detect = oe.detect_catastrophic_token_loop

    def _spy_detect(tids: Any, **kw: Any) -> tuple[int, int] | None:
        posthoc_calls.append(len(tids))
        return orig_detect(tids, **kw)

    monkeypatch.setattr(oe, "detect_catastrophic_token_loop", _spy_detect)

    def _fake_mm(**kw: Any):
        seen_detect_loops.append(kw.get("detect_loops"))
        seen_intervals.append(kw.get("loop_check_interval"))
        return [
            # Item 0: evicted early mid-decode (rotated -> retry_unrotated)
            BatchedMMItemResult(
                generated_ids=[loop_tok] * 64,
                prompt_tokens=32,
                hit_eos=False,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=3.0,
                image_grids=[(1, 4, 4)],
                evicted_loop=(1, 64),
                finish_reason="loop",
            ),
            # Item 1: healthy sibling
            BatchedMMItemResult(
                generated_ids=list(hello_ids),
                prompt_tokens=32,
                hit_eos=True,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=3.0,
                image_grids=[(1, 4, 4)],
                evicted_loop=None,
                finish_reason="stop",
            ),
            # Item 2: evicted early mid-decode (cropped -> retry_uncropped)
            BatchedMMItemResult(
                generated_ids=[loop_tok] * 64,
                prompt_tokens=32,
                hit_eos=False,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=3.0,
                image_grids=[(1, 4, 4)],
                evicted_loop=(1, 64),
                finish_reason="loop",
            ),
            # Item 3: evicted early mid-decode (uncropped upright -> retry_loop_breaker)
            BatchedMMItemResult(
                generated_ids=[loop_tok] * 64,
                prompt_tokens=32,
                hit_eos=False,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=3.0,
                image_grids=[(1, 4, 4)],
                evicted_loop=(1, 64),
                finish_reason="loop",
            ),
        ], {"rolling": True, "loop_evictions": 3}

    monkeypatch.setattr(oe, "batched_multimodal_generate", _fake_mm)

    crop_calls = {"n": 0}

    def _fake_crop(im: Image.Image, **_kw: Any) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
        idx = crop_calls["n"] % 4
        crop_calls["n"] += 1
        # Only item 2 reports a non-None crop box
        if idx == 2:
            return im, (2, 2, im.width - 2, im.height - 2)
        return im, None

    monkeypatch.setattr(oe, "crop_to_ink", _fake_crop)

    retry_calls: list[dict[str, Any]] = []

    def _spy_ocr_image(_src: Any, **kw: Any) -> OCRResult:
        retry_calls.append(dict(kw))
        meta = {}
        if kw.get("_force_loop_breaker"):
            meta["loop_trim"] = {"action": "trim_last_retry", "decoded_tokens": 2200, "kept_tokens": 40}
        return OCRResult(
            text="recovered",
            raw_text="recovered",
            backend_used="ovis:stub",
            finish_reason="stop",
            timings=OCRTimings(decode_ms=2.0, total_ms=3.0, generated_tokens=4),
            metadata=meta,
        )

    monkeypatch.setattr(stub, "ocr_image", _spy_ocr_image)

    rot_pre = OCRResult(
        text="raw",
        raw_text="raw",
        backend_used="apple-vision:accurate",
        lines=(),
        analysis=PageAnalysis(
            width=64,
            height=64,
            line_count=4,
            char_count=40,
            digit_ratio=0.1,
            currency_hits=0,
            mean_confidence=0.9,
            low_conf_line_ratio=0.0,
            median_line_height=0.05,
            inferred_rotation_cw=90,
            ink_crop_box_px=None,
            ink_area_ratio=1.0,
            estimated_columns=1,
            table_score=0.0,
            needs_vlm=True,
        ),
    )
    upright_pre = OCRResult(text="raw", raw_text="raw", backend_used="apple-vision:accurate")
    imgs = [Image.new("RGB", (64, 64), "white") for _ in range(4)]

    outs = stub.ocr_images(
        imgs,
        pre_analyses=[rot_pre, upright_pre, upright_pre, upright_pre],
        batch_size=4,
        max_tokens=1024,
        auto_loop_recover=True,
    )
    assert seen_detect_loops[-1] == [True, True, True, True]
    assert seen_intervals[-1] == 64
    # Post-hoc detect_catastrophic_token_loop ran ONLY on healthy item 1 (zero redundant scans on evicted 0, 2, 3)
    assert len(posthoc_calls) == 1
    assert outs[1].text == "Hello world!" and outs[1].finish_reason == "stop"
    assert outs[0].metadata["loop_recovery"]["action"] == "retry_unrotated"
    assert outs[0].metadata["loop_recovery"]["evicted_in_decode"] is True
    assert outs[0].metadata["loop_recovery"]["aborted_at_tokens"] == 64
    assert outs[2].metadata["loop_recovery"]["action"] == "retry_uncropped"
    assert outs[2].metadata["loop_recovery"]["evicted_in_decode"] is True
    assert outs[3].metadata["loop_recovery"]["action"] == "retry_loop_breaker"
    assert outs[3].metadata["loop_recovery"]["evicted_in_decode"] is True
    assert outs[3].metadata["loop_trim"]["action"] == "trim_last_retry"
    assert len(retry_calls) == 3

    # Guardrail 4-B: when auto_loop_recover=False, detect_loops is False and an unrecovered evicted slot emits finish_reason="loop"
    retry_calls.clear()
    posthoc_calls.clear()
    outs_off = stub.ocr_images(
        imgs,
        pre_analyses=[rot_pre, upright_pre, upright_pre, upright_pre],
        batch_size=4,
        max_tokens=1024,
        auto_loop_recover=False,
    )
    assert seen_detect_loops[-1] == [False, False, False, False]
    assert len(retry_calls) == 0
    assert len(posthoc_calls) == 0
    assert outs_off[0].finish_reason == "loop"
    assert outs_off[1].finish_reason == "stop"
    assert outs_off[2].finish_reason == "loop"
    assert outs_off[3].finish_reason == "loop"


def test_ovis_ocr_loop_breaker_decode_fn_spares_structural_and_breaks_loops_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `FastOvisOCREngine.ocr_image(..., loop_breaker=True)` passes `decode_fn` in both GPU & CPU paths."""
    from types import SimpleNamespace
    import fast_ocr.ovis_engine as oe
    from fast_shared.vision_preprocess import QwenVisionInputs

    vocab_n = 64
    eos_id = 0
    alt_tok = 60
    tok_map: dict[int, str] = {
        0: "",
        10: "\\frac",
        11: "{",
        12: "1",
        13: "}{",
        14: "2}",
        15: "3}",
        16: "4}",
        17: "5}",
        18: "6}",
        20: "|",
        21: " a ",
        22: " b ",
        23: "1\n",
        24: "2\n",
        25: "3\n",
        26: "4\n",
        27: "5\n",
        28: "<td>",
        29: "cell",
        30: "</td>",
        31: '"k"',
        32: '": ',
        33: '"v',
        34: '"',
        35: "if ",
        36: "x",
        37: " == ",
        38: "return",
        40: "the ",
        41: "quick ",
        42: "brown ",
        43: "fox",
        44: " one ",
        45: " two ",
        46: " three ",
        47: " four ",
        48: " five ",
        alt_tok: " alt",
    }

    class _Tok:
        vocab_size = vocab_n
        eos_token_id = eos_id
        stop_token_ids = frozenset({eos_id})

        def encode(self, _text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [1, 2]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            assert isinstance(ids, list)
            return "".join(tok_map.get(int(t), "") for t in ids)

    class _StubVis:
        spatial_merge_size = 2

        def __call__(self, _px: mx.array, _grid: list[tuple[int, int, int]]) -> mx.array:
            return mx.zeros((4, 8), dtype=mx.bfloat16)

    class _SeqLM:
        vocab_remap = None
        has_full_vocab_fallback = False
        cfg = SimpleNamespace(
            vocab_size=vocab_n,
            hidden_size=8,
            rot_dims=4,
            rope_theta=10000.0,
            mrope_section=(1, 1, 0),
            num_hidden_layers=1,
            layer_types=["full_attention"],
        )

        def __init__(self, seq: list[int]) -> None:
            self.vocab_n = vocab_n
            self._seq = seq
            self._step = 0

        def make_cache(self, **_kw: Any) -> list[Any]:
            return [SimpleNamespace(offset=0)]

        def embed_tokens(self, ids: mx.array) -> mx.array:
            return mx.zeros((int(ids.shape[0]), int(ids.shape[1]), 8), dtype=mx.bfloat16)

        def forward_hidden(
            self,
            input_ids: mx.array | None = None,
            cache: Any = None,
            inputs_embeds: mx.array | None = None,
            **_kw: Any,
        ) -> mx.array:
            _ = cache
            ref = inputs_embeds if inputs_embeds is not None else input_ids
            assert ref is not None
            return mx.zeros((int(ref.shape[0]), int(ref.shape[1]), 8), dtype=mx.bfloat16)

        def precompute_rope_trig(self, pos_mx: mx.array) -> tuple[mx.array, mx.array]:
            sh = (int(pos_mx.shape[0]), 1, int(pos_mx.shape[1]), 4)
            return mx.ones(sh, dtype=mx.bfloat16), mx.zeros(sh, dtype=mx.bfloat16)

        def project_logits(self, h: mx.array, full_vocab: bool = False) -> mx.array:
            _ = full_vocab
            lg = np.full((1, int(h.shape[1]), vocab_n), -20.0, dtype=np.float32)
            nxt = self._seq[self._step] if self._step < len(self._seq) else eos_id
            self._step += 1
            lg[0, -1, nxt] = 20.0
            lg[0, -1, alt_tok] = 17.0  # margin +3.0 < 8.0 penalty
            return mx.array(lg, dtype=mx.float32)

    monkeypatch.setattr(
        oe,
        "build_qwen_vision_inputs",
        lambda _img, **_kw: QwenVisionInputs(
            pixel_values=np.zeros((1, 4, 4, 3), dtype=np.float32),
            grid_thw=(1, 4, 4),
            resized_height=56,
            resized_width=56,
            num_visual_tokens=4,
        ),
    )

    def _run_seq(seq: list[int], *, temperature: float) -> tuple[str, list[int]]:
        eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
        eng.model_dir = Path("toy-ovis")
        eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [1, 1, 0]}}}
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
        eng.prefill_chunk_size = 0
        eng.max_tokens = 40
        eng.loop_breaker = True
        eng.auto_loop_recover = False
        eng.strip_headers_footers = False
        eng.normalize_faded_scans = False
        eng.continue_on_truncation = False
        eng.kv_i8 = "bf16"
        eng.gdn_state_mode = "fp32"
        eng.drop_white_patches = False
        eng.collect_logprob_confidence = "off"
        eng._confidence_worker = None
        eng.image_token_id = 5
        eng.vision_start_token_id = 3
        eng.vision_end_token_id = 4
        eng.video_token_id = 6
        eng.tokenizer = _Tok()  # type: ignore[assignment]
        eng.vocab_remap = None  # type: ignore[assignment]
        eng._new_to_old = np.arange(vocab_n, dtype=np.int32)
        eng._new_to_old_mx = None
        eng._old_to_new = None
        eng.vision_model = _StubVis()  # type: ignore[assignment]
        eng.lm = _SeqLM(seq)  # type: ignore[assignment]
        eng._vision_prepass = None
        eng._build_prompt_ids = lambda nv, _inst: [1, 3] + ([5] * nv) + [4, 7]  # type: ignore[method-assign]
        img = Image.new("RGB", (64, 64), "white")
        res = eng.ocr_image(img, speculative="off", temperature=temperature, max_tokens=len(seq))
        return res.raw_text, [int(t) for t in seq[:-1]]

    benign_seqs = {
        "latex": [10, 11, 12, 13, 14, 10, 11, 12, 13, 15, 10, 11, 12, 13, 16, 10, 11, 12, 13, 17, 10, 11, 12, 13, 18, eos_id],
        "markdown": [20, 21, 20, 22, 23, 20, 21, 20, 22, 24, 20, 21, 20, 22, 25, 20, 21, 20, 22, 26, 20, 21, 20, 22, 27, eos_id],
        "html": [28, 29, 30, 28, 23, 28, 29, 30, 28, 24, 28, 29, 30, 28, 25, 28, 29, 30, 28, 26, 28, 29, 30, 28, 27, eos_id],
        "json": [31, 32, 33, 34, 23, 31, 32, 33, 34, 24, 31, 32, 33, 34, 25, 31, 32, 33, 34, 26, 31, 32, 33, 34, 27, eos_id],
        "python": [35, 36, 37, 38, 23, 35, 36, 37, 38, 24, 35, 36, 37, 38, 25, 35, 36, 37, 38, 26, 35, 36, 37, 38, 27, eos_id],
    }
    loop_seqs = {
        "prose_4gram": [40, 41, 42, 43, 44, 40, 41, 42, 43, 45, 40, 41, 42, 43, 46, 40, 41, 42, 43, 47, 40, 41, 42, 43, 48, eos_id],
        "periodic_p1": [40] * 7 + [eos_id],
        "periodic_p2": [40, 41] * 4 + [40, eos_id],
    }

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        for temp in (0.0, 0.05):  # 0.0 -> _pick_token_gpu, 0.05 -> _pick_token
            for name, seq in benign_seqs.items():
                txt, ids = _run_seq(seq, temperature=temp)
                expected = "".join(tok_map[t] for t in ids)
                assert txt == expected, f"OvisOCR temp={temp} deflected benign {name}: {txt!r}"
                assert " alt" not in txt
            for name, seq in loop_seqs.items():
                txt, _ = _run_seq(seq, temperature=temp)
                assert " alt" in txt, f"OvisOCR temp={temp} failed to break loop {name}: {txt!r}"
    finally:
        mx.set_default_device(prev_dev)


def test_q4_quarot_windowed_scatter_and_rewind_preserves_visual_sinks_cpu() -> None:
    """Verify QuantizedKVCache(has_bf16_window=True) visual/sink/hot rows survive rolling scatter + rewind intact."""
    from fast_qwen3.multimodal_rolling import (  # noqa: PLC0415
        scatter_kv_and_rewind,
        scatter_single_item_cache_into_slot,
    )

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(202612)
        b_slots, h_kv, d = 3, 2, 64
        ac = GrowingKVCache(step=64, kv_i8="q4_quarot", kv_bf16_window=True)
        assert ac._qcache is not None and ac._qcache.has_bf16_window is True

        slot_kv_len = [0, 0, 0]
        slot_ref_k: dict[int, mx.array] = {}
        slot_ref_v: dict[int, mx.array] = {}
        # Admit 3 asymmetric visual prompts (40, 121, 150 tokens) with massive sink outliers in [0:8]
        for r, n_tok in ((0, 121), (1, 150), (2, 40)):
            ic = GrowingKVCache(step=64, kv_i8="q4_quarot", kv_bf16_window=True)
            k_np = rng.standard_normal((1, h_kv, n_tok, d)).astype(np.float32)
            v_np = rng.standard_normal((1, h_kv, n_tok, d)).astype(np.float32)
            k_np[0, :, :8, 0] = 42.0 + r
            v_np[0, :, :8, 1] = -37.0 - r
            k_mx = mx.array(k_np, dtype=mx.bfloat16)
            v_mx = mx.array(v_np, dtype=mx.bfloat16)
            ic.update_and_fetch(k_mx, v_mx)
            slot_ref_k[r] = k_mx
            slot_ref_v[r] = v_mx
            scatter_single_item_cache_into_slot(
                [ac], [ic], slot_r=r, b_slots=b_slots, slot_kv_len=slot_kv_len, new_len=n_tok, kv_step=64
            )
            assert ac._qcache.sink_len == 8
            assert ac.offset == max(slot_kv_len)

        # Verify all 3 slots preserved exact 0.0 BF16 visual sink tokens after multi-slot growth/sealing!
        k_all, v_all = ac._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
        mx.eval(k_all, v_all)
        for r in range(b_slots):
            assert float(mx.max(mx.abs(k_all[r : r + 1, :, :8, :] - slot_ref_k[r][:, :, :8, :])).item()) == 0.0
            assert float(mx.max(mx.abs(v_all[r : r + 1, :, :8, :] - slot_ref_v[r][:, :, :8, :])).item()) == 0.0

        # Run 25 decode steps (crossing a 32-token page-seal boundary!) with asymmetric accepted counts [2, 1, 3]
        for step_i in range(10):
            kv_prev = max(slot_kv_len)
            l_q = 3
            k_st = mx.array(rng.standard_normal((b_slots, h_kv, l_q, d)).astype(np.float32), dtype=mx.bfloat16)
            v_st = mx.array(rng.standard_normal((b_slots, h_kv, l_q, d)).astype(np.float32), dtype=mx.bfloat16)
            ac.update_and_fetch(k_st, v_st)
            n_acc = [2, 1, 3] if (step_i % 2 == 0) else [1, 3, 2]
            slot_kv_len = scatter_kv_and_rewind([ac], slot_kv_len, n_acc, kv_prev, l_q, b_slots)
            assert ac.offset == max(slot_kv_len)
            for r, na in enumerate(n_acc):
                slot_ref_k[r] = mx.concatenate([slot_ref_k[r], k_st[r : r + 1, :, :na, :]], axis=2)
                slot_ref_v[r] = mx.concatenate([slot_ref_v[r], v_st[r : r + 1, :, :na, :]], axis=2)

        k_fin, v_fin = ac._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
        mx.eval(k_fin, v_fin)
        for r in range(b_slots):
            # Visual sinks [0:8] MUST remain exact 0.0 BF16 after 10 asymmetric scatter+rewind+seal steps!
            assert float(mx.max(mx.abs(k_fin[r : r + 1, :, :8, :] - slot_ref_k[r][:, :, :8, :])).item()) == 0.0
            assert float(mx.max(mx.abs(v_fin[r : r + 1, :, :8, :] - slot_ref_v[r][:, :, :8, :])).item()) == 0.0
            # Newly scattered decode tail must be finite and closely match reference (within Q4 tolerance)
            ln_r = slot_kv_len[r]
            tail_err = float(
                mx.max(mx.abs(k_fin[r : r + 1, :, :ln_r, :] - slot_ref_k[r][:, :, :ln_r, :])).item()
            )
            assert tail_err < 0.75, f"slot {r} corrupted across scatter+rewind (max err={tail_err})"
    finally:
        mx.set_default_device(prev_dev)


def test_q4_quarot_equal_len_speculative_step_then_diverged_step_and_ragged_rewind_cpu() -> None:
    """Regression test for P0 #1 & P2 #10: equal-slot_kv_len speculative step + ragged rewind_to + shared-prefix guard."""
    from fast_qwen3.multimodal_rolling import (  # noqa: PLC0415
        build_ragged_attn_mask,
        scatter_kv_and_rewind,
        scatter_single_item_cache_into_slot,
    )
    from fast_shared.kv_quant import QuantizedKVCache  # noqa: PLC0415

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(202613)
        b_slots, h_q, h_kv, d = 2, 4, 2, 64
        scale = d**-0.5
        ac = GrowingKVCache(step=64, kv_i8="q4_quarot", kv_bf16_window=True)
        assert ac._qcache is not None

        # Admit 2 equal-length items (44 tokens each) so all(sl == kv_prev) is True!
        slot_kv_len = [0, 0]
        for r in range(b_slots):
            ic = GrowingKVCache(step=64, kv_i8="q4_quarot", kv_bf16_window=True)
            ic.update_and_fetch(
                mx.array(rng.standard_normal((1, h_kv, 44, d)).astype(np.float32), dtype=mx.bfloat16),
                mx.array(rng.standard_normal((1, h_kv, 44, d)).astype(np.float32), dtype=mx.bfloat16),
            )
            scatter_single_item_cache_into_slot(
                [ac], [ic], slot_r=r, b_slots=b_slots, slot_kv_len=slot_kv_len, new_len=44, kv_step=64
            )
        assert slot_kv_len == [44, 44]

        # Step 1: equal slot_kv_len, has_invalid=True (e.g. slot 0 has 3 draft tokens, slot 1 has 1 valid + 2 pad)
        kv_prev = max(slot_kv_len)
        l_q = 3
        d_mask = build_ragged_attn_mask(slot_kv_len, kv_prev, l_q, force_array_mask=True)
        assert isinstance(d_mask, mx.array)
        q1 = mx.array(rng.standard_normal((b_slots, h_q, l_q, d)).astype(np.float32), dtype=mx.bfloat16)
        k1 = mx.array(rng.standard_normal((b_slots, h_kv, l_q, d)).astype(np.float32), dtype=mx.bfloat16)
        v1 = mx.array(rng.standard_normal((b_slots, h_kv, l_q, d)).astype(np.float32), dtype=mx.bfloat16)
        out1 = ac.attend(q1, k1, v1, scale=scale, mask=d_mask, valid_lengths=mx.array([3, 1], dtype=mx.int32))
        mx.eval(out1)
        assert ac._qcache.row_ends is None
        slot_kv_len = scatter_kv_and_rewind([ac], slot_kv_len, [3, 1], kv_prev, l_q, b_slots)
        assert slot_kv_len == [47, 45]
        assert ac.offset == 47 and ac._qcache.row_ends is None

        # Step 2: diverged slot_kv_len ([47, 45]) speculative step -> must work cleanly with zero crash
        kv_prev2 = max(slot_kv_len)
        d_mask2 = build_ragged_attn_mask(slot_kv_len, kv_prev2, l_q, force_array_mask=True)
        q2 = mx.array(rng.standard_normal((b_slots, h_q, l_q, d)).astype(np.float32), dtype=mx.bfloat16)
        k2 = mx.array(rng.standard_normal((b_slots, h_kv, l_q, d)).astype(np.float32), dtype=mx.bfloat16)
        v2 = mx.array(rng.standard_normal((b_slots, h_kv, l_q, d)).astype(np.float32), dtype=mx.bfloat16)
        out2 = ac.attend(q2, k2, v2, scale=scale, mask=d_mask2, valid_lengths=mx.array([2, 3], dtype=mx.int32))
        mx.eval(out2)
        slot_kv_len = scatter_kv_and_rewind([ac], slot_kv_len, [2, 3], kv_prev2, l_q, b_slots)
        assert slot_kv_len == [49, 48] and ac.offset == 49

        # Verify QuantizedKVCache.rewind_to cleans/updates ragged row_ends & row_hot_lens cleanly
        qc_rag = QuantizedKVCache(step=64, bits=4, use_quarot=True, n_sinks=8, n_hot=32, page_size=32)
        k_rag = mx.array(rng.standard_normal((2, h_kv, 20, d)).astype(np.float32), dtype=mx.bfloat16)
        v_rag = mx.array(rng.standard_normal((2, h_kv, 20, d)).astype(np.float32), dtype=mx.bfloat16)
        qc_rag.write_ragged(k_rag, v_rag, [20, 12], page_align_hot=True)
        assert qc_rag.row_ends == [20, 12] and qc_rag.row_hot_lens == [12, 4]
        # scatter_decode_and_rewind must fail closed on ragged cache
        with pytest.raises(ValueError, match="rectangular"):
            qc_rag.scatter_decode_and_rewind([20, 12], [1, 1], 20, 1, 2)
        qc_rag.rewind_to(16)
        assert qc_rag.offset == 16 and qc_rag.row_ends == [16, 12] and qc_rag.row_hot_lens == [8, 4]
        qc_rag.rewind_to(12)
        assert qc_rag.offset == 12 and qc_rag.row_ends is None and qc_rag.row_hot_lens is None

        # Verify scatter_decode_and_rewind fails closed with attached shared prefix
        qc_pre = QuantizedKVCache(step=32, bits=4, use_quarot=True, n_sinks=8, n_hot=32, page_size=32)
        qc_pre.write(
            mx.array(rng.standard_normal((1, h_kv, 16, d)).astype(np.float32), dtype=mx.bfloat16),
            mx.array(rng.standard_normal((1, h_kv, 16, d)).astype(np.float32), dtype=mx.bfloat16),
        )
        qc_sh = QuantizedKVCache(step=32, bits=4, use_quarot=True, n_sinks=8, n_hot=32, page_size=32)
        qc_sh.attach_shared_prefix(qc_pre)
        with pytest.raises(ValueError, match="shared prefix"):
            qc_sh.scatter_decode_and_rewind([16], [1], 16, 1, 1)
    finally:
        mx.set_default_device(prev_dev)



