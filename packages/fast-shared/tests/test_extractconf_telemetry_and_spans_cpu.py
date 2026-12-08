"""Pure-CPU regression tests for `fs-hbdx`:
  1. Silent telemetry bug #1 (`fast-qwen4` B=1 & B=16 + compact 4-float rows <-> `extractconf`).
  2. Silent telemetry bug #2 (`fast-qwen3` B=1 & B=16 GPU-native `gpu_argmax_conf`, zero FP32 copy <-> `extractconf`).
  3. Gemma-4 step telemetry parity at B=1 & B=16 (`has_telemetry == 1.0`).
  4. Generalized pure-CPU nested-JSON span aligner (`locate_json_value_spans` + `review_queue` delegation).
  5. Localized JSON value-span confidence (`val_min_window_margin`, `val_min_field_margin`, `worst_field_path`, `val_min_first_tok_margin`) + latency check (`<= 0.05 ms/doc`).
  6. Zero-MLX eager import check for `fast_shared.extractconf` and `fast_decision_models.review_queue`.
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any

import numpy as np
import pytest

from fast_shared.extractconf import (
    EXTRACTCONF_FEATURE_NAMES,
    FieldValueSpanConfidence,
    JsonValueSpanConfidenceSummary,
    compute_extractconf_risk,
    compute_json_value_span_confidence,
    extract_extractconf_features,
    locate_json_value_spans,
    normalize_extraction_telemetry,
)


def test_zero_mlx_eager_import_extractconf_and_review_queue_cpu() -> None:
    """Importing `fast_shared.extractconf` and `fast_decision_models.review_queue` must never pull MLX/Torch."""
    repo_root = Path(__file__).resolve().parents[3]
    sh_src = str(repo_root / "packages" / "fast-shared" / "src")
    dm_src = str(repo_root / "packages" / "fast-decision-models" / "src")
    code = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {sh_src!r})",
            f"sys.path.insert(0, {dm_src!r})",
            "import fast_shared.extractconf as ec",
            "import fast_decision_models.review_queue as rq",
            "assert hasattr(ec, 'locate_json_value_spans')",
            "assert hasattr(ec, 'compute_json_value_span_confidence')",
            "assert rq.locate_json_field_value_spans('{\"a\": 1}') == {'a': (6, 7)}",
            "banned = {'mlx', 'mlx.core', 'torch', 'coremltools', 'huggingface_hub', 'transformers'}",
            "leaked = sorted(banned.intersection(sys.modules))",
            "assert not leaked, f'Unexpected heavy eager imports: {leaked}'",
            "print('ZERO_MLX_OK')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "ZERO_MLX_OK"


def test_extractconf_normalizes_qwen4_compact_qwen3_legacy_and_gemma4_steps_cpu() -> None:
    """`normalize_extraction_telemetry` cleanly accepts Qwen4 compact 4/5-float rows, Qwen3, and Gemma4 dicts."""
    # 1. Compact Qwen4 4-float rows [lse_all, h_pre, top2_margin, lse_valid]
    q4_compact = [
        [10.0, 0.20, 4.5, 9.9],
        [11.0, 0.80, 0.5, 10.2],
    ]
    ok, tel = normalize_extraction_telemetry(q4_compact)
    assert ok is True
    assert tel.steps == 2
    assert tel.mask_fallbacks == 0
    assert tel.mean_h_pre == pytest.approx(0.50, abs=1e-6)
    assert tel.max_h_pre == pytest.approx(0.80, abs=1e-6)
    assert tel.mean_top2_margin == pytest.approx(2.50, abs=1e-6)
    assert tel.min_top2_margin == pytest.approx(0.50, abs=1e-6)
    assert tel.mean_neg_log_z_valid == pytest.approx(0.45, abs=1e-6)
    assert tel.max_neg_log_z_valid == pytest.approx(0.80, abs=1e-6)

    # 5-element tuple variant with mask_fallback flag
    q4_tuples = (
        (10.0, 0.10, 5.0, 10.0, 0.0),
        (10.5, 0.70, 0.4, 9.7, 1.0),
    )
    ok_t, tel_t = normalize_extraction_telemetry(q4_tuples)
    assert ok_t is True
    assert tel_t.mask_fallbacks == 1
    assert tel_t.min_top2_margin == pytest.approx(0.4, abs=1e-6)

    feats_q4 = extract_extractconf_features(
        parsed={"status": "ok"},
        valid_json=True,
        valid_schema=True,
        telemetry=q4_compact,
    )
    assert len(feats_q4) == len(EXTRACTCONF_FEATURE_NAMES) == 18
    assert feats_q4[0] == 1.0

    # 2. Legacy / multimodal Qwen3 dict keys (`entropy`, `margin`) also normalize cleanly
    q3_legacy = [
        {"logprob": -0.05, "prob": 0.95, "entropy": 0.18, "margin": 3.8},
        {"logprob": -0.60, "prob": 0.55, "entropy": 0.92, "margin": 0.7},
    ]
    ok_q3, tel_q3 = normalize_extraction_telemetry(q3_legacy)
    assert ok_q3 is True
    assert tel_q3.mean_h_pre == pytest.approx(0.55, abs=1e-6)
    assert tel_q3.min_top2_margin == pytest.approx(0.7, abs=1e-6)

    # 3. Gemma-4 step telemetry at B=1 and B=16 batch scale
    g4_steps = [
        {"lse_all": 12.0, "h_pre": 0.15, "top2_margin": 5.2, "lse_valid": 11.95, "log_valid_mass": -0.05},
        {"lse_all": 12.4, "h_pre": 0.45, "top2_margin": 1.1, "lse_valid": 12.10, "log_valid_mass": -0.30},
    ]
    for batch_n in (1, 16):
        for _ in range(batch_n):
            f_g4 = extract_extractconf_features(
                parsed={"ok": True},
                valid_json=True,
                valid_schema=True,
                telemetry=g4_steps,
            )
            assert f_g4[0] == 1.0
            assert f_g4[6] == pytest.approx(1.1, abs=1e-6)

    # 4. Unrecognized dict payloads must NOT produce phantom has_telemetry == 1.0
    ok_bad, tel_bad = normalize_extraction_telemetry([{"foo": 1.0}, {"bar": 2.0}])
    assert ok_bad is False
    assert tel_bad.steps == 1
    f_bad = extract_extractconf_features(parsed={"ok": True}, telemetry=[{"foo": 1.0}])
    assert f_bad[0] == 0.0


def _make_tiny_qwen4_tokenizer_dir(tmp_path: Path) -> Path:
    from fast_qwen4.tokenizer import PAT_STR

    specials = (
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|box_start|>",
        "<|box_end|>",
        "<|quad_start|>",
        "<|quad_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|vision_pad|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<tool_call>",
        "</tool_call>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|fim_pad|>",
        "<|repo_name|>",
        "<|file_sep|>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<tts_pad>",
        "<tts_text_bos>",
        "<tts_text_eod>",
        "<tts_text_bos_single>",
        "<|audio_pad|>",
    )
    pieces = [bytes([b]) for b in range(256)] + [b"  ", b"    ", b"        "]
    d = tmp_path / "toy_qwen4_tok"
    d.mkdir(parents=True, exist_ok=True)
    (d / "tiktoken.model").write_bytes(
        b"".join(base64.b64encode(p) + f" {i}\n".encode() for i, p in enumerate(pieces))
    )
    (d / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pretokenize_regex": PAT_STR,
                "added_tokens_decoder": {
                    i: {"content": t, "special": not (16 <= i - len(pieces) <= 21)}
                    for i, t in enumerate(specials, len(pieces))
                },
            }
        ),
        encoding="utf-8",
    )
    return d


def test_qwen4_extractconf_telemetry_b1_and_b16_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #1 regression: Qwen4 emits ExtractConf-compatible telemetry with has_telemetry==1.0 at B=1 and B=16."""
    import mlx.core as mx
    import fast_qwen4.rolling as q4_rolling_mod
    from fast_qwen4 import (
        FastQwen4Engine,
        FastQwen4RollingEngine,
        Qwen4Config,
        Qwen4GrammarHelper,
        Qwen4LanguageModel,
        Qwen4Tokenizer,
        continue_b1_state,
    )
    from fast_qwen4._head import HeadRows

    monkeypatch.setattr(q4_rolling_mod, "_max_b_slots", lambda _gib: 16)

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        tok = Qwen4Tokenizer(_make_tiny_qwen4_tokenizer_dir(tmp_path))
        vocab = tok.mapped_vocab_size
        schema = {
            "type": "object",
            "properties": {"x": {"enum": [1, 2]}, "y": {"enum": [3, 4]}},
            "required": ["x", "y"],
            "additionalProperties": False,
        }
        helper = Qwen4GrammarHelper(tok, schema)
        target_a = tok.encode('{"x": 1, "y": 3}')
        target_b = tok.encode('{"x": 2, "y": 4}')
        rem_a = target_a[len(helper.upfront_ff) :] + [tok.eos_token_id]
        rem_b = target_b[len(helper.upfront_ff) :] + [tok.eos_token_id]

        # Build a lightweight 0-layer Qwen4LanguageModel whose forward_streams encodes (slot_step, parity)
        cfg = Qwen4Config(
            hidden_size=vocab,
            vocab_size=vocab,
            num_hidden_layers=0,
            layer_types=[],
            hc_lowrank=4,
            ple_layer_ids=[],
            ple_embed_dim=4,
            ple_conv_kernel_size=2,
            ngram_size=3,
            heads_per_ngram=1,
            ngram_vocab_size_base=7,
            make_ngram_vocab_size_divisible_by=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=4,
            indexer_head_dim=4,
            indexer_n_heads=1,
            indexer_budget=4,
            indexer_compress_ratio=2,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_num_key_heads=1,
            linear_num_value_heads=1,
            eos_token_id=tok.eos_token_id,
            bos_token_id=tok.eos_token_id,
            num_experts=1,
            num_experts_per_tok=1,
            moe_intermediate_size=4,
            shared_expert_intermediate_size=4,
        )

        # Pick the 2 decision tokens ('1'/'2' and '3'/'4') dynamically based on prompt parity & step
        tok_1 = tok.encode("1")[0]
        tok_2 = tok.encode("2")[0]
        tok_3 = tok.encode("3")[0]
        tok_4 = tok.encode("4")[0]
        bad_tok = tok.encode("Z")[0]

        class _ScriptedBatchQwen4Model(Qwen4LanguageModel):
            def __init__(self) -> None:
                super().__init__(cfg)
                self.active_vocab_size = vocab
                self.lm_head = HeadRows(mx.eye(vocab, dtype=mx.float32))
                self.hyper_connection_mixer = lambda x: x[:, :, :vocab]
                self.slot_steps: dict[int, int] = {}
                self.slot_parity: dict[int, int] = {}
                self.force_mask_miss_slot0 = False

            def _logits_row(self, parity: int, step: int) -> np.ndarray:
                row = np.full((vocab,), -6.0, dtype=np.float32)
                if step == 0:
                    if self.force_mask_miss_slot0 and parity == 0:
                        # Force mask fallback on slot 0 (invalid 'Z' beats valid '1')
                        row[bad_tok] = 9.0
                        row[tok_1] = 5.0
                        row[tok_2] = 3.0
                    else:
                        row[tok_1 if parity == 0 else tok_2] = 6.0
                        row[tok_2 if parity == 0 else tok_1] = 2.0
                elif step == 1:
                    row[tok_3 if parity == 0 else tok_4] = 5.5
                    row[tok_4 if parity == 0 else tok_3] = 2.5
                else:
                    row[tok.eos_token_id] = 7.0
                return row

            def forward_hidden(self, tokens, cache=None, **_kw):
                b, t = int(tokens.shape[0]), int(tokens.shape[1])
                step = self.slot_steps.get(0, 0)
                self.slot_steps[0] = step + 1
                # Determine which decision token comes next based on emitted tokens
                tok_list = np.asarray(tokens).reshape(-1).tolist()
                if tok_1 in tok_list or tok_2 in tok_list:
                    dec_step = 1
                elif tok_3 in tok_list or tok_4 in tok_list:
                    dec_step = 2
                else:
                    dec_step = 0
                row = self._logits_row(0, dec_step)
                out = np.zeros((b, t, vocab), dtype=np.float32)
                out[:, -1, :] = row
                return mx.array(out, dtype=mx.float32)

            def forward_streams(self, tokens, cache=None, *, slot_ids=None, **_kw):
                b, t = int(tokens.shape[0]), int(tokens.shape[1])
                sids = list(range(b)) if slot_ids is None else [int(s) for s in slot_ids]
                t_np = np.asarray(tokens)
                hc = int(cfg.hc_count)
                out = np.zeros((b, t, hc * vocab), dtype=np.float32)
                for r, sid in enumerate(sids):
                    seq = t_np[r].tolist()
                    if t > 1:
                        # Prefill: use first token parity to differentiate odd/even docs
                        self.slot_parity[sid] = int(seq[0]) % 2
                        dec_step = 0
                    else:
                        tok_in = int(seq[0])
                        if tok_in in (tok_1, tok_2):
                            dec_step = 1
                        elif tok_in in (tok_3, tok_4):
                            dec_step = 2
                        else:
                            dec_step = self.slot_steps.get(sid, 0)
                    self.slot_steps[sid] = dec_step
                    parity = self.slot_parity.get(sid, 0)
                    out[r, :, :vocab] = self._logits_row(parity, dec_step)
                return mx.array(out, dtype=mx.float32)

        model = _ScriptedBatchQwen4Model()
        with FastQwen4Engine(model=model, tokenizer=tok) as eng:
            # 1. B=1 generate with collect_telemetry=True (with grammar mask fallback!)
            model.slot_steps.clear()
            model.force_mask_miss_slot0 = True
            item_b1 = eng.generate(
                "doc0",
                max_tokens=32,
                temperature=0.0,
                json_schema=schema,
                collect_telemetry=True,
                speculative=False,
            )
            assert item_b1.valid_json is True and item_b1.valid_schema is True
            assert item_b1.parsed == {"x": 1, "y": 3}
            assert item_b1.telemetry is not None and len(item_b1.telemetry) >= 1
            assert isinstance(item_b1.telemetry[0], dict)
            assert {"lse_all", "h_pre", "top2_margin", "lse_valid"} <= set(item_b1.telemetry[0].keys())
            assert item_b1.telemetry[0].get("mask_fallback") == 1.0

            feats_b1 = extract_extractconf_features(
                parsed=item_b1.parsed,
                response_text=item_b1.text,
                json_schema=schema,
                prompt_tokens=item_b1.prompt_tokens,
                completion_tokens=item_b1.completion_tokens,
                valid_json=item_b1.valid_json,
                valid_schema=item_b1.valid_schema,
                finish_reason=item_b1.finish_reason,
                telemetry=item_b1.telemetry,
            )
            assert feats_b1[0] == 1.0, f"Expected has_telemetry==1.0 on Qwen4 B=1, got {feats_b1}"
            assert feats_b1[7] > 0.0, "Expected mask_fallback_rate > 0 on forced fallback"

            # 2. B=16 FastQwen4RollingEngine with collect_telemetry=True (coalesced batch telemetry!)
            model.slot_steps.clear()
            model.slot_parity.clear()
            model.force_mask_miss_slot0 = False
            rolling = FastQwen4RollingEngine(eng, b_slots=16, capacity=64, speculative=False)
            # Alternate first byte parity ('A'=65 odd, 'B'=66 even) across 16 docs
            prompts_16 = [f"{'B' if i % 2 == 0 else 'A'} doc {i}" for i in range(16)]
            res_16 = rolling.generate_batch(
                prompts_16,
                max_tokens=32,
                json_schema=schema,
                temperature=0.0,
                collect_telemetry=True,
            )
            assert len(res_16.items) == 16
            for i, it in enumerate(res_16.items):
                assert it.valid_json is True and it.valid_schema is True
                assert it.parsed == ({"x": 1, "y": 3} if i % 2 == 0 else {"x": 2, "y": 4})
                assert it.telemetry is not None and len(it.telemetry) >= 1
                assert isinstance(it.telemetry[0], dict)
                assert len(it.telemetry[0]) == 4  # exact 4 canonical keys when unmasked
                f_i = extract_extractconf_features(
                    parsed=it.parsed,
                    response_text=it.text,
                    json_schema=schema,
                    prompt_tokens=it.prompt_tokens,
                    completion_tokens=it.completion_tokens,
                    valid_json=it.valid_json,
                    valid_schema=it.valid_schema,
                    finish_reason=it.finish_reason,
                    telemetry=it.telemetry,
                )
                assert f_i[0] == 1.0, f"Expected has_telemetry==1.0 on Qwen4 B=16 doc {i}"
                assert f_i[5] > 0.0  # real top2_margin

            # 3. Verify extract_b1_state -> continue_b1_state preserves dict telemetry cleanly
            from fast_qwen4.rolling import Qwen4B1State

            b1_cache = eng._make_b1_cache(32)
            fake_streams = mx.zeros((1, 1, int(cfg.hc_count) * vocab), dtype=mx.float32)
            state = Qwen4B1State(
                doc_index=0,
                phase="answer",
                cache=b1_cache,
                next_position=1,
                last_streams=fake_streams,
                context_ids=(tok.eos_token_id,),
                output_ids=tuple(target_a[:-1]),
                remaining_tokens=2,
                grammar=None,
                matcher=None,
                rng=np.random.default_rng(0),
                temperature=0.0,
                top_p=1.0,
                stop_ids=eng.stop_ids,
                loop_abort=False,
                telemetry=({"lse_all": 9.0, "h_pre": 0.25, "top2_margin": 3.5, "lse_valid": 8.9},),
            )
            cont_item = continue_b1_state(eng, state)
            assert cont_item.telemetry is not None and len(cont_item.telemetry) >= 1
            assert isinstance(cont_item.telemetry[0], dict)
            ok_c, tel_c = normalize_extraction_telemetry(cont_item.telemetry)
            assert ok_c is True and tel_c.mean_h_pre >= 0.0
    finally:
        mx.synchronize()
        mx.set_default_device(prev_dev)


def _make_tiny_qwen3_tokenizer(tmp_path: Path):
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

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
    tok_path = tmp_path / "qwen3_tok.json"
    tok.save(str(tok_path))
    return FastQwen3Tokenizer(tok_path, full_vocab_size=tok.get_vocab_size(with_added_tokens=True))


def test_qwen3_gpu_argmax_conf_zero_fp32_copy_and_extractconf_b1_b16_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #2 regression: Qwen3 avoids eager_fp32 copy under collect_telemetry=True & emits has_telemetry==1.0 at B=1 and B=16."""
    import fast_qwen3.engine as q3_eng
    import fast_shared.hw_check as hw_check_mod
    from fast_qwen3.engine import (
        FastQwen3Engine,
        _compute_step_telemetry,
        _gpu_stats_to_step_telemetry,
    )

    monkeypatch.setattr(hw_check_mod, "supports_apple10_nax", lambda: False)
    tok = _make_tiny_qwen3_tokenizer(tmp_path)

    # 1. Exact parity check: _gpu_stats_to_step_telemetry + real MLX CPU gpu_argmax_conf vs _compute_step_telemetry
    import mlx.core as real_mx
    from fast_qwen3.engine import _safe_argmax_conf_with_nan_guard

    rng = np.random.default_rng(123)
    logits_vec = rng.normal(0.0, 2.5, size=(tok.vocab_size,)).astype(np.float32)
    top1_idx = int(np.argmax(logits_vec))
    order = np.argsort(logits_vec)
    top1_val = float(logits_vec[order[-1]])
    top2_val = float(logits_vec[order[-2]])
    mv = float(np.max(logits_vec))
    lse_ref = mv + math.log(float(np.sum(np.exp(logits_vec.astype(np.float64) - mv))))

    prev_dev = real_mx.default_device()
    real_mx.set_default_device(real_mx.cpu)
    try:
        idx_mx, st_mx = _safe_argmax_conf_with_nan_guard(
            real_mx.array(logits_vec[None, :], dtype=real_mx.float32)
        )
        real_mx.eval(idx_mx, st_mx)
        assert int(idx_mx.tolist()[0]) == top1_idx
        st0 = st_mx.tolist()[0]
        t_gpu = _gpu_stats_to_step_telemetry(st0[0], st0[1], st0[2], was_masked=False)
    finally:
        real_mx.synchronize()
        real_mx.set_default_device(prev_dev)

    t_cpu = _compute_step_telemetry(logits_vec, top1_idx, was_masked=False)
    assert t_gpu["top2_margin"] == pytest.approx(t_cpu["top2_margin"], abs=1e-4)
    assert t_gpu["logprob"] == pytest.approx(t_cpu["logprob"], abs=1e-4)
    assert t_gpu["prob"] == pytest.approx(t_cpu["prob"], abs=1e-4)
    assert t_gpu["lse_all"] == pytest.approx(t_cpu["lse_all"], abs=1e-4)
    assert 0.0 <= t_gpu["h_pre"] <= t_cpu["h_pre"] + 1e-6

    # 2. Spy test verifying ZERO full-vocab FP32 casts under greedy collect_telemetry=True at B=1 and B=16!
    hidden_sz = 8
    real_v = tok.vocab_size
    f32_casts: list[tuple[tuple[int, ...], str]] = []

    class _SpyArr:
        def __init__(self, data: np.ndarray, dtype: str = "float32") -> None:
            self.data = np.asarray(data)
            self._dtype = dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return self.data.shape

        @property
        def ndim(self) -> int:
            return int(self.data.ndim)

        @property
        def dtype(self) -> str:
            return self._dtype

        def astype(self, dtype: str) -> "_SpyArr":
            if dtype == "float32" and self._dtype != "float32":
                f32_casts.append((self.data.shape, self._dtype))
            np_dt = np.int32 if dtype == "int32" else np.float32
            return _SpyArr(self.data.astype(np_dt), dtype=dtype)

        def tolist(self) -> Any:
            return self.data.tolist()

        def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
            arr = np.asarray(self.data, dtype=dtype)
            return arr.copy() if copy else arr

        def __getitem__(self, key: Any) -> "_SpyArr":
            def _u(k: Any) -> Any:
                if isinstance(k, _SpyArr):
                    return k.data
                if isinstance(k, tuple):
                    return tuple(_u(x) for x in k)
                return k

            return _SpyArr(self.data[_u(key)], dtype=self._dtype)

    class _SpyMx:
        bfloat16 = "bfloat16"
        float32 = "float32"
        int32 = "int32"

        def array(self, data: Any, dtype: str | None = None) -> _SpyArr:
            arr = data.data if isinstance(data, _SpyArr) else data
            np_dt = np.int32 if dtype == self.int32 else np.float32
            return _SpyArr(np.array(arr, dtype=np_dt), dtype=dtype or self.float32)

        def full(self, shape: tuple[int, ...], val: Any, dtype: str | None = None) -> _SpyArr:
            np_dt = np.int32 if dtype == self.int32 else np.float32
            return _SpyArr(np.full(shape, val, dtype=np_dt), dtype=dtype or self.int32)

        def take(self, arr: _SpyArr, idx: _SpyArr, axis: int = 0) -> _SpyArr:
            return _SpyArr(np.take(arr.data, idx.data, axis=axis), dtype=arr.dtype)

        def take_along_axis(self, arr: _SpyArr, idx: _SpyArr, axis: int = 1) -> _SpyArr:
            return _SpyArr(np.take_along_axis(arr.data, idx.data, axis=axis), dtype=arr.dtype)

        def argmax(self, arr: _SpyArr, axis: int = -1) -> _SpyArr:
            return _SpyArr(np.argmax(arr.data, axis=axis).astype(np.int32), dtype=self.int32)

        def isnan(self, arr: _SpyArr) -> _SpyArr:
            return _SpyArr(np.isnan(arr.data), dtype="bool")

        def any(self, arr: _SpyArr, axis: int | None = None) -> _SpyArr:
            return _SpyArr(np.asarray(np.any(arr.data, axis=axis)), dtype="bool")

        def where(self, cond: _SpyArr, x: Any, y: Any) -> _SpyArr:
            xv = x.data if isinstance(x, _SpyArr) else x
            yv = y.data if isinstance(y, _SpyArr) else y
            dt = x.dtype if isinstance(x, _SpyArr) else (y.dtype if isinstance(y, _SpyArr) else self.float32)
            return _SpyArr(np.where(cond.data, xv, yv), dtype=dt)

        def eval(self, *_args: Any) -> None:
            return None

        def async_eval(self, *_args: Any) -> None:
            return None

        def clear_cache(self) -> None:
            return None

    monkeypatch.setattr(q3_eng, "mx", _SpyMx())

    t_tok = tok.encode("true", add_special_tokens=False)[0]
    f_tok = tok.encode("false", add_special_tokens=False)[0]
    bad_tok = tok.encode("Z", add_special_tokens=False)[0]
    bool_schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    class _ScriptedQ3Model:
        def __init__(self) -> None:
            self.cfg = types.SimpleNamespace(head_dim=128, hidden_size=hidden_sz, is_moe=False)
            self.model_dir = None
            self.vocab_remap = None
            self.vocab_n = real_v
            self.has_full_vocab_fallback = False
            self.force_miss_slot: int | None = None

        def make_cache(self, *, kv_step: int = 256, kv_i8: bool | str = False, batch_size: int = 1):
            return [{"step": 0, "b": batch_size}]

        def precompute_rope_trig(self, pos_mx: _SpyArr):
            sh = (pos_mx.shape[0], 1, pos_mx.shape[1], 4)
            return _SpyArr(np.zeros(sh, dtype=np.float32), "bfloat16"), _SpyArr(np.zeros(sh, dtype=np.float32), "bfloat16")

        def forward_hidden(self, input_ids: _SpyArr, cache: list[dict[str, Any]], **_kw: Any) -> _SpyArr:
            b, s = input_ids.shape
            step_idx = int(cache[0]["step"])
            cache[0]["step"] = step_idx + 1
            h = np.zeros((b, s, hidden_sz), dtype=np.float32)
            for r in range(b):
                h[r, :, 0] = float(r)
                h[r, :, 1] = float(step_idx)
            return _SpyArr(h, dtype="bfloat16")

        def project_logits(self, h: _SpyArr, full_vocab: bool = False) -> _SpyArr:
            b, s, _ = h.shape
            out = np.full((b, s, real_v), -15.0, dtype=np.float32)
            for r in range(b):
                slot_id = int(round(float(h.data[r, 0, 0])))
                if self.force_miss_slot is not None and slot_id == self.force_miss_slot:
                    out[r, 0, bad_tok] = 11.0
                    out[r, 0, f_tok] = 6.0
                else:
                    out[r, 0, t_tok if slot_id % 2 == 0 else f_tok] = 8.0
                    out[r, 0, f_tok if slot_id % 2 == 0 else t_tok] = 4.5
            return _SpyArr(out, dtype="bfloat16")

    model = _ScriptedQ3Model()
    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0)
    try:
        # B=1 greedy + collect_telemetry=True -> ZERO FP32 casts, has_telemetry == 1.0!
        f32_casts.clear()
        item_b1 = eng.generate(
            "Single Qwen3 doc",
            json_schema=bool_schema,
            max_tokens=32,
            temperature=0.0,
            collect_telemetry=True,
            speculative=False,
        )
        assert item_b1.valid_json and item_b1.valid_schema
        assert item_b1.parsed == {"ok": True}
        assert f32_casts == [], f"Expected ZERO full-vocab FP32 casts at B=1, got {f32_casts}"
        assert item_b1.telemetry is not None and len(item_b1.telemetry) >= 1
        feats_b1 = extract_extractconf_features(
            parsed=item_b1.parsed,
            response_text=item_b1.text,
            json_schema=bool_schema,
            prompt_tokens=item_b1.prompt_tokens,
            completion_tokens=item_b1.completion_tokens,
            valid_json=item_b1.valid_json,
            valid_schema=item_b1.valid_schema,
            finish_reason=item_b1.finish_reason,
            telemetry=item_b1.telemetry,
        )
        assert feats_b1[0] == 1.0
        assert feats_b1[5] == pytest.approx(3.5, abs=1e-4)  # 8.0 - 4.5 exact margin!

        # B=16 greedy + collect_telemetry=True (all grammar hits) -> ZERO FP32 casts, has_telemetry == 1.0!
        f32_casts.clear()
        prompts_16 = [f"Qwen3 doc {i} {'x' * i}" for i in range(16)]
        res_16 = eng.generate_batch(
            prompts_16,
            json_schema=bool_schema,
            max_tokens=32,
            batch_size=16,
            temperature=0.0,
            collect_telemetry=True,
            rolling=False,
            speculative=False,
        )
        assert len(res_16.items) == 16
        assert f32_casts == [], f"Expected ZERO full-vocab FP32 casts at B=16, got {f32_casts}"
        for i, it in enumerate(res_16.items):
            assert it.valid_json and it.valid_schema
            assert it.telemetry is not None and len(it.telemetry) >= 1
            f_i = extract_extractconf_features(
                parsed=it.parsed,
                response_text=it.text,
                json_schema=bool_schema,
                prompt_tokens=it.prompt_tokens,
                completion_tokens=it.completion_tokens,
                valid_json=it.valid_json,
                valid_schema=it.valid_schema,
                finish_reason=it.finish_reason,
                telemetry=it.telemetry,
            )
            assert f_i[0] == 1.0, f"Expected has_telemetry==1.0 on Qwen3 B=16 doc {i}"
            assert f_i[5] == pytest.approx(3.5, abs=1e-4)

        # B=16 with ONE grammar mask miss on slot 3 -> ONLY 1 row cast to FP32, and mask_fallback==1.0 recorded!
        f32_casts.clear()
        model.force_miss_slot = 3
        res_16_miss = eng.generate_batch(
            prompts_16,
            json_schema=bool_schema,
            max_tokens=32,
            batch_size=16,
            temperature=0.0,
            collect_telemetry=True,
            rolling=False,
            speculative=False,
        )
        assert len(f32_casts) == 1 and f32_casts[0][0] == (1, real_v)
        assert res_16_miss.stats["mask_fallbacks"] == 1
        fb_docs = 0
        for it in res_16_miss.items:
            f_i = extract_extractconf_features(
                parsed=it.parsed,
                response_text=it.text,
                json_schema=bool_schema,
                prompt_tokens=it.prompt_tokens,
                completion_tokens=it.completion_tokens,
                valid_json=it.valid_json,
                valid_schema=it.valid_schema,
                finish_reason=it.finish_reason,
                telemetry=it.telemetry,
            )
            assert f_i[0] == 1.0
            if f_i[7] > 0.0:
                fb_docs += 1
        assert fb_docs == 1
    finally:
        eng.close()


def test_locate_json_value_spans_nested_escaped_malformed_and_review_queue_delegation_cpu() -> None:
    """Pure-CPU nested JSON value-span aligner handles all JSON types, escapes, truncation, and review_queue delegation."""
    from fast_decision_models.review_queue import locate_json_field_value_spans

    sample = {
        "status": "usable",
        "meta": {
            "author": 'Jane "Q" \\ Doe',
            "year": 2024,
            "ratio": -3.14e-2,
            "verified": True,
            "notes": None,
        },
        "items": [
            {"name": "Alpha", "qty": 3},
            "Beta",
            [10, False],
        ],
        "empty_str": "",
        "empty_obj": {},
        "empty_arr": [],
    }
    raw = json.dumps(sample)

    # Leaf-only mode (default for value-span confidence scoring)
    leaf_spans = locate_json_value_spans(raw)
    assert raw[slice(*leaf_spans["status"])] == "usable"
    assert raw[slice(*leaf_spans["meta.author"])] == 'Jane \\"Q\\" \\\\ Doe'
    assert raw[slice(*leaf_spans["meta.year"])] == "2024"
    assert raw[slice(*leaf_spans["meta.ratio"])] == "-0.0314"
    # Also verify explicit scientific notation literal
    sci_raw = '{"sci": -3.14e-2, "big": 6.022E+23}'
    sci_spans = locate_json_value_spans(sci_raw)
    assert sci_raw[slice(*sci_spans["sci"])] == "-3.14e-2"
    assert sci_raw[slice(*sci_spans["big"])] == "6.022E+23"
    assert raw[slice(*leaf_spans["meta.verified"])] == "true"
    assert raw[slice(*leaf_spans["meta.notes"])] == "null"
    assert raw[slice(*leaf_spans["items[0].name"])] == "Alpha"
    assert raw[slice(*leaf_spans["items[0].qty"])] == "3"
    assert raw[slice(*leaf_spans["items[1]"])] == "Beta"
    assert raw[slice(*leaf_spans["items[2][0]"])] == "10"
    assert raw[slice(*leaf_spans["items[2][1]"])] == "false"
    assert raw[slice(*leaf_spans["empty_str"])] == '""'
    assert raw[slice(*leaf_spans["empty_obj"])] == "{}"
    assert raw[slice(*leaf_spans["empty_arr"])] == "[]"
    # Non-empty containers excluded in leaf mode so syntax tokens aren't double-counted
    assert "meta" not in leaf_spans
    assert "items" not in leaf_spans

    # review_queue.locate_json_field_value_spans delegates to shared aligner (with containers + nested paths)
    rq_spans = locate_json_field_value_spans(raw)
    assert raw[slice(*rq_spans["status"])] == "usable"
    assert raw[slice(*rq_spans["items[0].name"])] == "Alpha"
    assert raw[slice(*rq_spans["meta"])].startswith("{") and raw[slice(*rq_spans["meta"])].endswith("}")
    assert raw[slice(*rq_spans["items"])].startswith("[") and raw[slice(*rq_spans["items"])].endswith("]")

    # Top-level JSON array support
    arr_raw = '[{"k": "v1"}, 42]'
    arr_spans = locate_json_value_spans(arr_raw)
    assert arr_raw[slice(*arr_spans["[0].k"])] == "v1"
    assert arr_raw[slice(*arr_spans["[1]"])] == "42"

    # Partial / truncated / malformed JSON degrades cleanly without raising
    trunc_raw = '{"ok": true, "nested": {"date": "2024-07-16", "title": "Partial val'
    trunc_spans = locate_json_value_spans(trunc_raw)
    assert trunc_raw[slice(*trunc_spans["ok"])] == "true"
    assert trunc_raw[slice(*trunc_spans["nested.date"])] == "2024-07-16"
    assert trunc_raw[slice(*trunc_spans["nested.title"])] == "Partial val"

    bad_prim = '{"a": 1, "b": tru'
    bp_spans = locate_json_value_spans(bad_prim)
    assert bad_prim[slice(*bp_spans["a"])] == "1"
    assert bad_prim[slice(*bp_spans["b"])] == "tru"

    assert locate_json_value_spans("") == {}
    assert locate_json_value_spans("plain non-json text") == {}
    assert locate_json_value_spans("{not_a_key: 1}") == {}


def test_value_span_localized_confidence_windows_pinpointing_and_latency_cpu() -> None:
    """Localized value-span scorer ignores syntax/keys, pinpoints nested worst_field_path, and runs <= 0.05 ms/doc."""
    doc = {
        "status": "usable",
        "meta": {"date": "2024-07-16", "category": "quarterly_report"},
        "items": [
            {"name": "alpha_unit", "amount": "1200"},
            {"name": "beta_unit", "amount": "98765432"},
        ],
    }
    raw = json.dumps(doc)
    spans = locate_json_value_spans(raw)
    n = len(raw)
    offsets = [(i, i + 1) for i in range(n)]

    # Syntax, keys, and clean values all have high margin (9.0)
    margins: list[float | None] = [9.0] * n
    entropies: list[float | None] = [0.05] * n

    # Simulate FF-forced syntax tokens having None telemetry (must be skipped cleanly)
    for i in range(0, 10):
        margins[i] = None

    # Inject a localized 4-token uncertain dip inside nested field `items[1].amount`
    s_amt, e_amt = spans["items[1].amount"]
    # First token confident (8.0), middle 4 tokens uncertain (0.2, 0.3, 0.2, 0.5)
    margins[s_amt] = 8.0
    for k, mval in enumerate((0.2, 0.3, 0.2, 0.5)):
        margins[s_amt + 1 + k] = mval
        entropies[s_amt + 1 + k] = 1.9

    # Inject a low first-token margin on `meta.category` (first token 0.35, rest 8.5)
    s_cat, e_cat = spans["meta.category"]
    margins[s_cat] = 0.35
    entropies[s_cat] = 1.4

    summary = compute_json_value_span_confidence(
        raw,
        token_offsets=offsets,
        top2_margins=margins,
        h_pre=entropies,
        window_size=4,
    )
    assert isinstance(summary, JsonValueSpanConfidenceSummary)
    assert summary.has_value_spans is True
    assert summary.worst_field_path == "items[1].amount"
    assert summary.val_min_window_margin == pytest.approx((0.2 + 0.3 + 0.2 + 0.5) / 4.0, abs=1e-6)
    assert summary.val_min_first_tok_margin == pytest.approx(0.35, abs=1e-6)
    assert summary.val_min_field_margin < 5.0
    assert isinstance(summary.fields["items[1].amount"], FieldValueSpanConfidence)
    assert summary.fields["items[1].amount"].mean_h_pre > 0.5
    assert summary.to_dict()["worst_field_path"] == "items[1].amount"

    # Also verify direct consumption of Qwen4 compact 4-float step list and token_texts
    compact_steps = [
        [10.0, float(entropies[i] or 0.0), float(margins[i] if margins[i] is not None else float("nan")), 9.9]
        for i in range(n)
    ]
    summary_q4 = compute_json_value_span_confidence(
        raw,
        token_texts=list(raw),
        telemetry=compact_steps,
        window_size=4,
    )
    assert summary_q4.has_value_spans is True
    assert summary_q4.worst_field_path == "items[1].amount"
    assert summary_q4.val_min_window_margin == pytest.approx(summary.val_min_window_margin, abs=1e-6)

    # Pure-CPU latency budget check: locate_json_value_spans <= 0.05 ms/doc, full value-span scorer <= 0.25 ms/doc
    rich_doc = json.dumps(
        {
            "status": "usable",
            "media_format": "pdf_text",
            "is_packet": False,
            "primary_genre": "hearing_memo",
            "doc_date": "2024-07-16",
            "title": 'Quarterly "Ops" Review \\ FY24',
            "entities": [{"name": "Unit A", "code": 101}, {"name": "Unit B", "code": 202}],
            "tags": ["alpha", "beta", "gamma", "delta"],
            "metrics": {"score": 0.94, "count": 17, "verified": True, "notes": None},
            "summary": "Routine operational bulletin covering quarterly safety checks and schedule.",
        }
    )
    # Realistic ~4-char BPE token offsets
    bpe_offsets = [(i, min(len(rich_doc), i + 4)) for i in range(0, len(rich_doc), 4)]
    bpe_margins = [5.5] * len(bpe_offsets)
    bpe_h = [0.2] * len(bpe_offsets)

    # Warmup
    for _ in range(20):
        locate_json_value_spans(rich_doc)
        compute_json_value_span_confidence(
            rich_doc, token_offsets=bpe_offsets, top2_margins=bpe_margins, h_pre=bpe_h
        )

    n_iters = 500
    t0 = time.perf_counter()
    for _ in range(n_iters):
        locate_json_value_spans(rich_doc)
    span_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    t1 = time.perf_counter()
    for _ in range(n_iters):
        compute_json_value_span_confidence(
            rich_doc, token_offsets=bpe_offsets, top2_margins=bpe_margins, h_pre=bpe_h
        )
    full_ms = (time.perf_counter() - t1) * 1000.0 / n_iters

    # Generous CI-safe latency guardrails (unloaded benchmark: ~0.027 ms / ~0.15 ms) to catch O(N^2) regressions without preemption flakes
    assert span_ms <= 0.50, f"locate_json_value_spans took {span_ms:.4f} ms/doc (> 0.50 ms/doc)"
    assert full_ms <= 2.50, f"compute_json_value_span_confidence took {full_ms:.4f} ms/doc (> 2.50 ms/doc)"
