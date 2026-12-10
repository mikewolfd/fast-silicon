"""CPU/MLX unit tests for lazy optional vision support in `fast-gemma4`."""

from __future__ import annotations

import glob
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_gemma4.cli import build_parser
from fast_gemma4.engine import FastGemma4Engine
from fast_gemma4.model import FastGemma4Model
from fast_gemma4.tokenizer import FastGemma4Tokenizer


def test_import_fast_gemma4_does_not_load_vision_or_pil() -> None:
    """Importing `fast_gemma4` must never eagerly import `fast_shared.gemma4_vision` or `PIL`."""
    code = (
        "import sys, fast_gemma4; "
        "assert 'fast_shared.gemma4_vision' not in sys.modules; "
        "assert 'PIL' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout


def _find_any_gemma4_tokenizer() -> Path | None:
    patterns = [
        os.path.expanduser("~/.cache/huggingface/hub/models--lmstudio-community--gemma-4-E2B-it-MLX-4bit/snapshots/*/tokenizer.json"),
        os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--gemma-4-*/snapshots/*/tokenizer.json"),
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return Path(matches[0])
    return None


def test_expand_multimodal_prompt_ids_variants() -> None:
    tok_path = _find_any_gemma4_tokenizer()
    if tok_path is None:
        pytest.skip("No local Gemma-4 tokenizer.json cached")
    eng = object.__new__(FastGemma4Engine)
    eng.tokenizer = FastGemma4Tokenizer(tok_path)

    # 1. Explicit structured message with image part
    ids1, spans1 = eng._expand_multimodal_prompt_ids(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Transcribe."}]}],
        [6],
        system_prompt=None,
        use_chat_template=True,
        enable_thinking=False,
        boi_token_id=255999,
        image_token_id=258880,
        eoi_token_id=258882,
    )
    assert len(spans1) == 1
    s0, s1 = spans1[0]
    assert s1 - s0 == 6
    assert ids1[s0 - 1] == 255999
    assert ids1[s0:s1] == [258880] * 6
    assert ids1[s1] == 258882

    # 2. Implicit plain string prompt inserts images right after `<|turn>user\n`
    ids2, spans2 = eng._expand_multimodal_prompt_ids(
        "Read both pages.",
        [4, 5],
        system_prompt=None,
        use_chat_template=True,
        enable_thinking=False,
        boi_token_id=255999,
        image_token_id=258880,
        eoi_token_id=258882,
    )
    assert len(spans2) == 2
    assert ids2[spans2[0][0] : spans2[0][1]] == [258880] * 4
    assert ids2[spans2[1][0] : spans2[1][1]] == [258880] * 5
    user_hdr = eng.tokenizer.encode("<|turn>user\n", add_special_tokens=False)
    hdr_end = spans2[0][0] - 1
    assert ids2[hdr_end - len(user_hdr) : hdr_end] == user_hdr

    # 3. Mismatched explicit `<|image|>` count raises ValueError
    with pytest.raises(ValueError, match="Expected 2"):
        eng._expand_multimodal_prompt_ids(
            "Only one <|image|> marker",
            [3, 3],
            system_prompt=None,
            use_chat_template=True,
            enable_thinking=False,
            boi_token_id=255999,
            image_token_id=258880,
            eoi_token_id=258882,
        )


def test_compute_pli_from_embeds_and_vision_mask() -> None:
    m = object.__new__(FastGemma4Model)
    m.act_dtype = mx.bfloat16
    m.eps = 1e-6
    m.window_size = 4
    m.ple_dim = 4
    m.num_layers = 2
    m._n_early_pli_layers = 1
    m._ple_mmap_i8 = None
    m._ple_mmap_scales = None
    m._etpl_14_groups = 0
    m._etpl_14_wcols = 0
    m.embed_tokens_per_layer_scale = mx.array(2.0, dtype=mx.bfloat16)
    m.per_layer_projection_scale = mx.array(0.25, dtype=mx.bfloat16)
    m.per_layer_projection_norm_w = mx.ones((4,), dtype=mx.bfloat16)
    m.per_layer_input_scale = mx.array(0.707, dtype=mx.bfloat16)
    m.embed_tokens_per_layer = nn.Embedding(16, 8)
    m.per_layer_model_projection = nn.Linear(8, 8, bias=False)
    m.pli_proj_14 = nn.Linear(8, 4, bias=False)

    emb = mx.ones((1, 5, 8), dtype=mx.bfloat16)
    ple_toks = mx.array([[2, 0, 0, 3, 1]], dtype=mx.int32)
    pli_e14 = m._compute_pli_from_embeds(emb, ple_toks, early14=True)
    pli_full = m._compute_pli_from_embeds(emb, ple_toks, early14=False)
    assert pli_e14 is not None and pli_e14.shape == (1, 5, 1, 4)
    assert pli_full is not None and pli_full.shape == (1, 5, 2, 4)

    # Bidirectional mask within same image block (tokens 1..3) and causal across text/different images
    vis_group_ids = np.array([-1, 0, 0, 0, -1, 1, 1, -1], dtype=np.int32)
    mask_full = m._build_vision_sdpa_mask(0, 8, 0, 8, vis_group_ids, is_full=True)
    mx.eval(mask_full)
    assert mask_full.dtype == mx.bfloat16
    mask_np = np.asarray(mask_full.astype(mx.float32))
    # Token 1 inside image 0 sees future token 3 (same image), NOT text token 0's reverse? No, 1->0 allowed causal, 0->1 forbidden
    assert mask_np[0, 1] == float("-inf")
    assert mask_np[1, 3] == 0.0
    # Image 0 token 1 does NOT see image 1 token 5
    assert mask_np[1, 5] == float("-inf")
    # Text token 4 sees image 0 (0.0) but NOT future image 1 (-inf)
    assert mask_np[4, 2] == 0.0
    assert mask_np[4, 5] == float("-inf")

    # Sliding window enforces distance < 4 on cross-block pairs
    mask_swa = m._build_vision_sdpa_mask(0, 8, 0, 8, vis_group_ids, is_full=False)
    mx.eval(mask_swa)
    swa_np = np.asarray(mask_swa.astype(mx.float32))
    assert swa_np[7, 1] == float("-inf")
    assert swa_np[7, 5] == 0.0


def test_cli_generate_image_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "generate",
            "--image",
            "/tmp/p1.png",
            "--image",
            "/tmp/p2.png",
            "--max-soft-tokens",
            "1120",
            "--max-tokens",
            "128",
            "Read pages.",
        ]
    )
    assert args.cmd == "generate"
    assert args.image == ["/tmp/p1.png", "/tmp/p2.png"]
    assert args.max_soft_tokens == 1120
    assert args.prompt == "Read pages."


def test_multimodal_generate_mtp_dispatch_and_fallbacks(monkeypatch) -> None:
    """Verify greedy multimodal generate dispatches to `run_decode_mtp` when available and falls back cleanly."""
    import threading
    from types import SimpleNamespace
    import fast_gemma4.engine as eng_mod

    eng = object.__new__(FastGemma4Engine)
    eng._gpu_lock = threading.Lock()
    eng.mtp_draft_k = 3
    eng._engine_apple10_nax = lambda: True  # type: ignore[method-assign]
    eng._prepare_multimodal_prefill = lambda prompt, images, **kw: (  # type: ignore[method-assign]
        [2, 10, 11],
        mx.zeros((1, 3, 8), dtype=mx.bfloat16),
        0.01,
        2,
    )
    fake_grammar = SimpleNamespace(
        upfront_ff=[101, 102],
        validate_token_sequence=lambda ids: list(ids) == [101, 102, 201, 202],
    )
    eng.get_grammar = lambda schema, **kw: fake_grammar  # type: ignore[method-assign]

    provide_last_x = True

    class _FakeModel:
        window_size = 512
        embed_scale = mx.array(1.0, dtype=mx.bfloat16)

        @staticmethod
        def embed_tokens(arr: mx.array) -> mx.array:
            return mx.zeros((int(arr.shape[0]), int(arr.shape[1]), 8), dtype=mx.bfloat16)

        @staticmethod
        def prefill_prefix(_xs: Any) -> dict[str, Any]:
            return {}

        @staticmethod
        def make_batch_cache(_pkv: Any, **_kw: Any) -> dict[str, Any]:
            return {"_last_x_in": mx.zeros((1, 1, 8), dtype=mx.bfloat16)} if provide_last_x else {}

        @staticmethod
        def prefill_multimodal_b1(pids: Any, _embeds: Any, _cache: Any, apply_softcap: bool = True):
            assert apply_softcap is True
            return mx.zeros((1, 1, 16)), mx.array([len(pids)], dtype=mx.int32)

    eng.model = _FakeModel()  # type: ignore[assignment]
    eng.tokenizer = SimpleNamespace(
        stop_token_ids=frozenset({1}),
        decode=lambda ids, skip_special_tokens=True: "{" + ",".join(str(x) for x in ids) + "}",
    )  # type: ignore[assignment]

    fake_drafter = object()
    eng._maybe_ensure_mtp_drafter = (  # type: ignore[method-assign]
        lambda *, use_ane, batch_w, temperature, speculative=None, has_grammar=False: (
            fake_drafter if (not use_ane and batch_w == 1 and temperature <= 0.0 and speculative is not False) else None
        )
    )

    calls: list[str] = []

    def _fake_mtp(model, drafter, stop_ids, gram, lg0, ob0, cache, B, **kw):
        calls.append("mtp")
        assert drafter is fake_drafter and B == 1
        assert kw["doc_prompts"] == [[2, 10, 11, 101, 102]]
        return {
            "decode_sec": 0.02,
            "gen_toks": [[201, 202]],
            "used_speculative": True,
            "speculative_backend": "mtp",
            "mtp_accept_rate": 0.75,
        }

    def _fake_batch(model, stop_ids, gram, lg0, ob0, cache, B, **kw):
        calls.append("batch")
        assert B == 1
        return {
            "decode_sec": 0.04,
            "gen_toks": [[201, 202]],
            "used_speculative": False,
            "speculative_backend": None,
        }

    monkeypatch.setattr(eng_mod, "run_decode_mtp", _fake_mtp)
    monkeypatch.setattr(eng_mod, "run_decode_batch", _fake_batch)

    # 1. Default greedy call routes to MTP and prepends upfront_ff cleanly
    it_mtp = eng.generate("Extract", images=[np.zeros((48, 48, 3), dtype=np.uint8)], json_schema={"type": "object"})
    assert calls == ["mtp"]
    assert it_mtp.token_ids == [101, 102, 201, 202]
    assert it_mtp.text == "{101,102,201,202}"
    assert it_mtp.valid_schema is True
    assert eng.last_multimodal_stats["used_speculative"] is True
    assert eng.last_multimodal_stats["speculative_backend"] == "mtp"
    assert eng.last_multimodal_stats["mtp_accept_rate"] == 0.75

    # 2. speculative=False falls back cleanly to run_decode_batch
    calls.clear()
    _ = eng.generate("Extract", images=[np.zeros((48, 48, 3), dtype=np.uint8)], speculative=False)
    assert calls == ["batch"]
    assert eng.last_multimodal_stats["used_speculative"] is False
    assert eng.last_multimodal_stats["speculative_backend"] is None

    # 3. Non-greedy temperature > 0.0 falls back cleanly to run_decode_batch
    calls.clear()
    _ = eng.generate("Extract", images=[np.zeros((48, 48, 3), dtype=np.uint8)], temperature=0.5)
    assert calls == ["batch"]

    # 4. Missing cache["_last_x_in"] falls back safely to run_decode_batch
    calls.clear()
    provide_last_x = False
    _ = eng.generate("Extract", images=[np.zeros((48, 48, 3), dtype=np.uint8)])
    assert calls == ["batch"]


def test_multimodal_and_batch_preserve_caller_peak_memory_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `FastGemma4Engine._generate_multimodal` and `generate_batch` never erase caller peak memory."""
    import threading
    from types import SimpleNamespace
    import fast_gemma4.engine as eng_mod

    reset_calls = 0

    def _spy_reset() -> None:
        nonlocal reset_calls
        reset_calls += 1

    monkeypatch.setattr(eng_mod.mx, "reset_peak_memory", _spy_reset)

    eng = object.__new__(FastGemma4Engine)
    eng._gpu_lock = threading.Lock()
    eng.default_mode = "gpu"
    eng.profile = "auto"
    eng.ane_available = False
    eng.default_max_b_slots = 8
    eng.mtp_drafter = None
    eng._engine_apple10_nax = lambda: False  # type: ignore[method-assign]
    eng._has_mtp_drafter_candidate = lambda: False  # type: ignore[method-assign]
    eng._maybe_ensure_mtp_drafter = lambda **_kw: None  # type: ignore[method-assign]
    eng._maybe_get_ane_ring = lambda *_a, **_kw: None  # type: ignore[method-assign]
    eng._effective_ane_ring_variant = lambda: "fp16"  # type: ignore[method-assign]
    eng.resolve_call_kv_i8 = lambda **_kw: False  # type: ignore[method-assign]
    eng.get_prefix_kv = lambda _sys_ids: {"l_sys": 0}  # type: ignore[method-assign]
    eng.encode_prompts = lambda prompts, **_kw: [[2, 10] for _ in prompts]  # type: ignore[method-assign]
    eng._prepare_multimodal_prefill = lambda *_a, **_kw: (  # type: ignore[method-assign]
        [2, 10, 11],
        mx.zeros((1, 3, 8), dtype=mx.bfloat16),
        0.0,
        1,
    )

    class _TinyModel:
        window_size = 512
        embed_scale = mx.array(1.0, dtype=mx.bfloat16)

        @staticmethod
        def embed_tokens(arr: mx.array) -> mx.array:
            return mx.zeros((int(arr.shape[0]), int(arr.shape[1]), 8), dtype=mx.bfloat16)

        @staticmethod
        def prefill_prefix(_xs: Any) -> dict[str, Any]:
            return {}

        @staticmethod
        def make_batch_cache(_pkv: Any, **_kw: Any) -> dict[str, Any]:
            return {}

        @staticmethod
        def prefill_multimodal_b1(_pids: Any, _embeds: Any, _cache: Any, apply_softcap: bool = True):
            return mx.zeros((1, 1, 8)), mx.array([3], dtype=mx.int32)

    eng.model = _TinyModel()  # type: ignore[assignment]
    eng.tokenizer = SimpleNamespace(
        bos_token_id=2,
        stop_token_ids=frozenset({1}),
        decode=lambda ids, skip_special_tokens=True: "ok",
    )  # type: ignore[assignment]

    monkeypatch.setattr(
        eng_mod,
        "run_decode_batch",
        lambda *_a, **_kw: {"decode_sec": 0.01, "gen_toks": [[5]], "used_speculative": False},
    )
    monkeypatch.setattr(
        eng_mod,
        "run_decode_rolling",
        lambda *_a, **_kw: {
            "gen_toks": [[5]],
            "prefill_sec": 0.0,
            "decode_sec": 0.01,
            "tot_out_tok": 1,
            "ff_tokens": 0,
            "llm_steps": 1,
            "ff_early14_steps": 0,
            "mask_fallbacks": 0,
            "used_speculative": False,
        },
    )

    _ = eng.generate("hi", images=[np.zeros((8, 8, 3), dtype=np.uint8)], speculative=False)
    _ = eng.generate_batch(["hi"], mode="gpu", speculative=False)
    assert reset_calls == 0


def test_multimodal_online_catastrophic_loop_abort_cpu() -> None:
    """Verify `_generate_multimodal` aborts runaway `p=1` & `p>8` loops online instead of spinning to `max_tokens=4096`."""
    import threading
    from types import SimpleNamespace

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        vocab_n = 64
        eng = object.__new__(FastGemma4Engine)
        eng._gpu_lock = threading.Lock()
        eng.mtp_draft_k = 3
        eng._engine_apple10_nax = lambda: False  # type: ignore[method-assign]
        eng._prepare_multimodal_prefill = lambda *_a, **_kw: (  # type: ignore[method-assign]
            [2, 3, 4],
            mx.zeros((1, 3, 8), dtype=mx.bfloat16),
            0.0,
            1,
        )

        # Tokens: 1=EOS, 10..21=p12 cycle, 30=<td>, 31=</td>, 32=<tr>, 33=</tr>, 34=0.00, 40..59=row labels
        tok_map = {30: "<td>", 31: "</td>", 32: "<tr>", 33: "</tr>", 34: "0.00"}
        eng.tokenizer = SimpleNamespace(
            stop_token_ids=frozenset({1}),
            decode=lambda ids, skip_special_tokens=True: "".join(tok_map.get(int(t), f"w{int(t)}") for t in ids),
        )  # type: ignore[assignment]

        dense_table_seq = [
            tok
            for row_i in range(16)
            for tok in (32, 30, 40 + (row_i % 20), 31, 30, 31, 30, 34, 31, 30, 31, 30, 34, 31, 33)
        ]  # 240 tokens of real dense HTML table markup followed by EOS
        p12_cycle = list(range(10, 22))
        mode_box = {"mode": "p12", "step": 0}

        def _next_logits_np() -> np.ndarray:
            arr = np.full((1, 1, vocab_n), -20.0, dtype=np.float32)
            idx = mode_box["step"]
            mode_box["step"] += 1
            if mode_box["mode"] == "p12":
                tid = p12_cycle[idx % len(p12_cycle)]
            elif mode_box["mode"] == "p1":
                tid = 13
            else:
                tid = dense_table_seq[idx] if idx < len(dense_table_seq) else 1
            # Huge margin ensures penalty alone does not break loop, exercising online abort!
            arr[0, 0, tid] = 40.0
            return arr

        class _LoopModel:
            window_size = 512
            swa_layers = [0]
            full_layers = [1]
            new_to_old = np.arange(vocab_n, dtype=np.int32)
            old_to_new = np.arange(vocab_n, dtype=np.int32)
            embed_scale = mx.array(1.0, dtype=mx.bfloat16)

            @staticmethod
            def embed_tokens(arr: mx.array) -> mx.array:
                return mx.zeros((int(arr.shape[0]), int(arr.shape[1]), 8), dtype=mx.bfloat16)

            @staticmethod
            def prefill_prefix(_xs: Any) -> dict[str, Any]:
                return {}

            @staticmethod
            def make_batch_cache(_pkv: Any, **_kw: Any) -> dict[str, Any]:
                return {"swa_cap": 512, "l_sys": 0, "_last_x_in": mx.zeros((1, 1, 8), dtype=mx.bfloat16)}

            @staticmethod
            def compact_cache(cache: dict[str, Any], _keep: Any) -> dict[str, Any]:
                return cache

            @staticmethod
            def prefill_multimodal_b1(_pids: Any, _embeds: Any, cache: dict[str, Any], apply_softcap: bool = True):
                return mx.array(_next_logits_np()), mx.array([3], dtype=mx.int32)

            @staticmethod
            def forward_step_ragged(toks: mx.array, cache: dict[str, Any], off_b: mx.array, apply_softcap: bool = True, **_kw: Any):
                _ = (cache, off_b, apply_softcap)
                return mx.array(_next_logits_np())

            @staticmethod
            def forward_verify_mtp_slot(verify_toks: mx.array, cache: dict[str, Any], off_cur: mx.array, slot_idx: Any = None, return_logits: bool = False):
                _ = (cache, off_cur, slot_idx, return_logits)
                b_cur, l_q = int(verify_toks.shape[0]), int(verify_toks.shape[1])
                x_step = mx.zeros((b_cur, l_q, 8), dtype=mx.bfloat16)
                cols = []
                for _j in range(l_q):
                    cols.append(int(np.argmax(_next_logits_np()[0, 0])))
                am_mx = mx.array([cols], dtype=mx.int32)
                return x_step, am_mx

            @staticmethod
            def _apply_lm_head(_x: Any, apply_softcap: bool = True) -> mx.array:
                arr = np.full((1, 1, vocab_n), -20.0, dtype=np.float32)
                arr[0, 0, 13] = 40.0
                return mx.array(arr)

        class _LoopDrafter:
            @staticmethod
            def draft_k(anchor_mx: mx.array, _seed: Any, _cache: Any, _off: Any, cur_k: int, slot_idx: Any = None):
                return mx.full((int(anchor_mx.shape[0]), int(cur_k)), 13, dtype=mx.int32)

        eng.model = _LoopModel()  # type: ignore[assignment]

        # 1. run_decode_batch path: p=12 cycle aborts early well below max_tokens=4096
        eng._maybe_ensure_mtp_drafter = lambda **_kw: None  # type: ignore[method-assign]
        mode_box["mode"] = "p12"
        mode_box["step"] = 0
        it_p12 = eng.generate("OCR", images=[np.zeros((16, 16, 3), dtype=np.uint8)], max_tokens=4096, speculative=False)
        assert it_p12.finish_reason == "length"
        assert eng.last_multimodal_stats["loop_aborted"] is True
        assert 144 <= it_p12.completion_tokens < 256

        # 2. run_decode_batch path: normal 240-token dense <td>/<tr> table is NOT falsely aborted
        mode_box["mode"] = "table"
        mode_box["step"] = 0
        it_tbl = eng.generate("OCR", images=[np.zeros((16, 16, 3), dtype=np.uint8)], max_tokens=4096, speculative=False)
        assert it_tbl.finish_reason == "stop"
        assert eng.last_multimodal_stats["loop_aborted"] is False
        assert it_tbl.completion_tokens == len(dense_table_seq)

        # 3. run_decode_mtp path: p=1 runaway cycle aborts early well below max_tokens=4096
        eng._maybe_ensure_mtp_drafter = lambda **_kw: _LoopDrafter()  # type: ignore[method-assign]
        mode_box["mode"] = "p1"
        mode_box["step"] = 0
        it_mtp_loop = eng.generate("OCR", images=[np.zeros((16, 16, 3), dtype=np.uint8)], max_tokens=4096)
        assert it_mtp_loop.finish_reason == "length"
        assert eng.last_multimodal_stats["loop_aborted"] is True
        assert it_mtp_loop.completion_tokens < 64
    finally:
        mx.set_default_device(prev_dev)


def _write_tiny_gemma4_vision_ckpt(
    dst: Path,
    *,
    num_layers: int = 6,
    num_kv_shared: int = 3,
    ple_dim: int = 64,
    use_bidirectional_vision: bool = False,
    attention_k_eq_v: bool = False,
    vocab_size: int = 32,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    head_dim: int = 128,
    global_head_dim: int = 128,
    n_q_heads: int = 2,
    n_kv_heads: int = 1,
    n_global_kv_heads: int = 1,
    sliding_window: int = 16,
    seed: int = 42,
) -> Path:
    """Create a real tiny Gemma-4 safetensors checkpoint for un-mocked multimodal slot prefill tests."""
    import json
    from fast_gemma4.packager import array_to_raw_tensor, write_safetensors_dir

    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    first_kv_shared = num_layers - num_kv_shared
    layer_types = [
        "full_attention" if (i % 2 == 1 or i == first_kv_shared - 1 or i == num_layers - 1) else "sliding_attention"
        for i in range(num_layers)
    ]

    tcfg: dict[str, Any] = {
        "num_hidden_layers": num_layers,
        "num_kv_shared_layers": num_kv_shared,
        "layer_types": layer_types,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "hidden_size_per_layer_input": ple_dim,
        "head_dim": head_dim,
        "global_head_dim": global_head_dim,
        "num_attention_heads": n_q_heads,
        "num_key_value_heads": n_kv_heads,
        "num_global_key_value_heads": n_global_kv_heads,
        "sliding_window": sliding_window,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "tie_word_embeddings": True,
        "attention_k_eq_v": attention_k_eq_v,
    }
    if use_bidirectional_vision:
        tcfg["use_bidirectional_attention"] = "vision"

    cfg: dict[str, Any] = {
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "boi_token_id": 25,
        "image_token_id": 26,
        "eoi_token_id": 27,
        "text_config": tcfg,
    }

    p = "language_model.model"
    tensors: dict[str, Any] = {
        f"{p}.embed_tokens.weight": array_to_raw_tensor(
            rng.normal(0.0, 0.08, (vocab_size, hidden_size)).astype(np.float32), "BF16"
        ),
        f"{p}.norm.weight": array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16"),
    }
    if ple_dim > 0:
        tensors[f"{p}.embed_tokens_per_layer.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (vocab_size, num_layers * ple_dim)).astype(np.float32), "BF16"
        )
        tensors[f"{p}.per_layer_projection_norm.weight"] = array_to_raw_tensor(
            np.ones((ple_dim,), dtype=np.float32), "BF16"
        )
        tensors[f"{p}.per_layer_model_projection.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.04, (num_layers * ple_dim, hidden_size)).astype(np.float32), "BF16"
        )

    for i in range(num_layers):
        lp = f"{p}.layers.{i}"
        is_full = layer_types[i] == "full_attention"
        hd = global_head_dim if is_full else head_dim
        is_shared = i >= first_kv_shared
        eff_keqv = attention_k_eq_v and is_full
        l_nkv = n_global_kv_heads if eff_keqv else n_kv_heads
        tensors[f"{lp}.input_layernorm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[f"{lp}.post_attention_layernorm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[f"{lp}.pre_feedforward_layernorm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[f"{lp}.post_feedforward_layernorm.weight"] = array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16")
        tensors[f"{lp}.layer_scalar"] = array_to_raw_tensor(np.array([1.0], dtype=np.float32), "BF16")
        tensors[f"{lp}.self_attn.q_norm.weight"] = array_to_raw_tensor(np.ones((hd,), dtype=np.float32), "BF16")
        tensors[f"{lp}.self_attn.q_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (n_q_heads * hd, hidden_size)).astype(np.float32), "BF16"
        )
        if not is_shared:
            tensors[f"{lp}.self_attn.k_norm.weight"] = array_to_raw_tensor(np.ones((hd,), dtype=np.float32), "BF16")
            tensors[f"{lp}.self_attn.k_proj.weight"] = array_to_raw_tensor(
                rng.normal(0.0, 0.08, (l_nkv * hd, hidden_size)).astype(np.float32), "BF16"
            )
            if not eff_keqv:
                tensors[f"{lp}.self_attn.v_proj.weight"] = array_to_raw_tensor(
                    rng.normal(0.0, 0.08, (l_nkv * hd, hidden_size)).astype(np.float32), "BF16"
                )
        tensors[f"{lp}.self_attn.o_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (hidden_size, n_q_heads * hd)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.mlp.gate_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (intermediate_size, hidden_size)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.mlp.up_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (intermediate_size, hidden_size)).astype(np.float32), "BF16"
        )
        tensors[f"{lp}.mlp.down_proj.weight"] = array_to_raw_tensor(
            rng.normal(0.0, 0.08, (hidden_size, intermediate_size)).astype(np.float32), "BF16"
        )
        if ple_dim > 0:
            tensors[f"{lp}.post_per_layer_input_norm.weight"] = array_to_raw_tensor(
                np.ones((hidden_size,), dtype=np.float32), "BF16"
            )
            tensors[f"{lp}.per_layer_input_gate.weight"] = array_to_raw_tensor(
                rng.normal(0.0, 0.08, (ple_dim, hidden_size)).astype(np.float32), "BF16"
            )
            tensors[f"{lp}.per_layer_projection.weight"] = array_to_raw_tensor(
                rng.normal(0.0, 0.08, (hidden_size, ple_dim)).astype(np.float32), "BF16"
            )

    write_safetensors_dir(dst, tensors)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (dst / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"vocab": {"<pad>": 0}}}), encoding="utf-8")
    return dst


def test_generate_multimodal_batch_rolling_and_delegation_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `generate_multimodal_batch` (`n=1` fallback, `n>=2` rolling) with real un-mocked `forward_embeds_into_slots`."""
    import threading
    from types import SimpleNamespace
    import fast_gemma4.engine as eng_mod
    from fast_gemma4.engine import GenerationItem

    eng = object.__new__(FastGemma4Engine)
    eng._gpu_lock = threading.Lock()
    eng._is_low_ram = True
    eng.default_max_b_slots = 64

    b1_calls: list[Any] = []
    eng._generate_multimodal = lambda p, imgs, **_kw: (  # type: ignore[method-assign]
        b1_calls.append((p, len(imgs)))
        or GenerationItem("{\"ok\":true}", {"ok": True}, [5], 10, 1, True, True, "stop")
    )
    eng.last_multimodal_stats = {"vision_sec": 0.01, "prefill_sec": 0.02, "decode_sec": 0.03}

    r1 = eng.generate_batch(
        ["doc0"],
        images_list=[[np.zeros((8, 8, 3), dtype=np.uint8)]],
        max_tokens=16,
    )
    assert len(b1_calls) == 1
    assert r1.stats["multimodal_rolling"] is False
    assert r1.items[0].parsed == {"ok": True}

    # Multi-doc rolling path (n=2): real tiny FastGemma4Model exercising forward_embeds_into_slots end-to-end!
    ckpt = _write_tiny_gemma4_vision_ckpt(
        tmp_path / "e2b_roll",
        num_layers=6,
        num_kv_shared=3,
        ple_dim=64,
        hidden_size=64,
        head_dim=128,
        global_head_dim=128,
    )
    real_model = FastGemma4Model(
        model_dir=ckpt,
        ple_mmap=False,
        ple_tier_profile="off",
        use_mpp=False,
        lm_head_mode="bf16_mpp",
        use_fused_softcap_argmax=False,
    )
    orig_prefill_ref = real_model.prefill_slots_lazy_lg

    vis_batches: list[int] = []
    rng = np.random.default_rng(19)
    vis_feats_fixed = [
        mx.array(rng.normal(0.0, 0.4, (4, 64)).astype(np.float32), dtype=mx.bfloat16) for _ in range(2)
    ]

    class _FakeVis:
        cfg = SimpleNamespace(
            boi_token_id=25,
            image_token_id=26,
            eoi_token_id=27,
            default_output_length=4,
            patch_size=4,
            pooling_kernel_size=1,
        )

        def encode_images(self, vinputs, batch_size=8):
            vis_batches.append(len(vinputs))
            return [vis_feats_fixed[i][: vi.num_soft_tokens] for i, vi in enumerate(vinputs)]

    eng._ensure_vision_model = lambda: _FakeVis()  # type: ignore[method-assign]
    eng.tokenizer = SimpleNamespace(
        stop_token_ids=frozenset({1}),
        decode=lambda ids, skip_special_tokens=True: '{"ok":true}',
    )  # type: ignore[assignment]
    eng._expand_multimodal_prompt_ids = (  # type: ignore[method-assign]
        lambda p, cnts, **_kw: ([2, 3, 25] + [26] * int(cnts[0]) + [27, 4 if p == "doc0" else 5, 6], [(3, 3 + int(cnts[0]))])
    )
    eng.get_prefix_kv = lambda sys_ids: real_model.prefill_prefix(sys_ids)  # type: ignore[method-assign]
    eng.model = real_model

    # Instrument forward_embeds_into_slots to verify EarlyExit14 skips upper shared layers live
    embeds_slot_calls = 0
    orig_feis = real_model.forward_embeds_into_slots
    shared_called_during_prefill: list[int] = []
    in_feis = {"active": False}

    for idx_l in range(real_model.first_kv_shared, real_model.num_layers):
        orig_o = real_model.layers[idx_l]["o_proj"]

        def _make_guard(li: int, fn: Any) -> Any:
            def _guarded(x: mx.array) -> mx.array:
                if in_feis["active"]:
                    shared_called_during_prefill.append(li)
                return fn(x)
            return _guarded

        real_model.layers[idx_l]["o_proj"] = _make_guard(idx_l, orig_o)

    def _spy_feis(*args: Any, **kwargs: Any) -> None:
        nonlocal embeds_slot_calls
        embeds_slot_calls += 1
        in_feis["active"] = True
        try:
            orig_feis(*args, **kwargs)
        finally:
            in_feis["active"] = False

    real_model.forward_embeds_into_slots = _spy_feis  # type: ignore[method-assign]

    seen_roll_kw: dict[str, Any] = {}
    prefill_logits_box: list[mx.array] = []

    def _fake_roll(m, _stops, _g, pkv, tagged_sufs, **kw):
        seen_roll_kw.update(kw)
        assert callable(m.prefill_slots_lazy_lg)
        sc = m.make_slot_cache(
            pkv,
            batch_size=int(kw["b_slots"]),
            doc_cap_full=int(kw["doc_cap_full"]),
            swa_ring_cap=int(kw["swa_ring_cap"]),
            kv_i8=bool(kw["kv_i8"]),
        )
        lg, am, next_offs = m.prefill_slots_lazy_lg(
            tagged_sufs,
            list(range(len(tagged_sufs))),
            sc,
            return_logits=True,
        )
        mx.eval(lg, am)
        prefill_logits_box.append(lg)
        assert bool(mx.all(mx.isfinite(lg)))
        assert len(next_offs) == len(tagged_sufs)
        return {
            "gen_toks": [[5, 6] for _ in tagged_sufs],
            "prefill_sec": 0.01,
            "decode_sec": 0.02,
            "tot_out_tok": 2 * len(tagged_sufs),
            "ff_tokens": 0,
        }

    monkeypatch.setattr(eng_mod, "run_decode_rolling", _fake_roll)
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    r2 = eng.generate_batch(["doc0", "doc1"], images_list=[[img], [img]], max_tokens=32, batch_size=8)
    assert vis_batches == [2]
    assert embeds_slot_calls >= 1
    assert shared_called_during_prefill == [], f"Dead shared layers ran during prefill: {shared_called_during_prefill}"
    assert len(prefill_logits_box) == 1 and prefill_logits_box[0].shape == (2, 1, 32)
    assert seen_roll_kw["b_slots"] == 2
    assert seen_roll_kw["kv_i8"] is False  # short ctx <= 1024 defaults kv_i8=False
    assert seen_roll_kw["swa_ring_cap"] >= 1024
    assert r2.stats["multimodal_rolling"] is True
    assert r2.stats["valid_json_count"] == 2
    assert eng.model.prefill_slots_lazy_lg == orig_prefill_ref


def test_multimodal_skips_loop_guard_when_grammar_active_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_generate_multimodal` passes `self.model` unwrapped when `grammar` is set and wraps otherwise."""
    import threading
    from types import SimpleNamespace
    import mlx.core as mx
    import fast_gemma4.engine as eng_mod
    from fast_gemma4.engine import _MultimodalLoopGuardModel

    eng = object.__new__(FastGemma4Engine)
    eng._gpu_lock = threading.Lock()
    eng.default_mode = "gpu"
    eng.mtp_draft_k = None
    eng.last_multimodal_stats = None
    eng._engine_apple10_nax = lambda: True  # type: ignore[method-assign]
    eng._maybe_ensure_mtp_drafter = lambda **_kw: None  # type: ignore[method-assign]
    eng._prepare_multimodal_prefill = lambda *_a, **_kw: ([10, 11], mx.zeros((1, 2, 4), dtype=mx.bfloat16), 0.0, 1)  # type: ignore[method-assign]
    eng.get_grammar = lambda *_a, **_kw: SimpleNamespace(  # type: ignore[method-assign]
        upfront_ff=[],
        validate_token_sequence=lambda _ids: True,
    )
    eng.tokenizer = SimpleNamespace(
        stop_token_ids=frozenset({2}),
        decode=lambda _ids, skip_special_tokens=True: '{"ok": true}',
    )
    base_model = SimpleNamespace(
        window_size=512,
        prefill_prefix=lambda _p: None,
        make_batch_cache=lambda *_a, **_kw: {},
        prefill_multimodal_b1=lambda *_a, **_kw: (mx.zeros((1, 1, 8)), mx.zeros((1, 1, 4))),
    )
    eng.model = base_model

    seen_models: list[Any] = []

    def _fake_decode_batch(model, *_a, **_kw):
        seen_models.append(model)
        return {"decode_sec": 0.01, "gen_toks": [[5]], "used_speculative": False}

    monkeypatch.setattr(eng_mod, "run_decode_batch", _fake_decode_batch)
    img = np.zeros((8, 8, 3), dtype=np.uint8)

    it_json = eng._generate_multimodal("extract", [img], json_schema='{"type": "object"}', max_tokens=32, temperature=0.0)
    assert seen_models[-1] is base_model
    assert it_json.valid_schema is True

    _ = eng._generate_multimodal("ocr page", [img], json_schema=None, max_tokens=32, temperature=0.0)
    assert isinstance(seen_models[-1], _MultimodalLoopGuardModel)
    assert seen_models[-1]._inner is base_model


def test_forward_embeds_into_slots_early14_zero_ulp_parity_and_skips_shared_cpu(tmp_path: Path) -> None:
    """Verify `forward_embeds_into_slots` wires EarlyExit14 (skips dead shared layers) with exact 0.0 ULP parity vs B=1."""
    ckpt = _write_tiny_gemma4_vision_ckpt(
        tmp_path / "e2b_ee14",
        num_layers=6,
        num_kv_shared=3,
        ple_dim=64,
        hidden_size=64,
        head_dim=128,
        global_head_dim=128,
        sliding_window=8,
        seed=71,
    )
    model = FastGemma4Model(
        model_dir=ckpt,
        ple_mmap=False,
        ple_tier_profile="off",
        use_mpp=False,
        lm_head_mode="bf16_mpp",
        use_fused_softcap_argmax=False,
    )
    assert model.first_kv_shared == 3 and model.num_layers == 6

    # Instrument _compute_pli_from_embeds and layer projections to prove EarlyExit14 execution bounds
    seen_early14: list[bool] = []
    orig_pli = model._compute_pli_from_embeds

    def _spy_pli(inputs_embeds: mx.array, ple_toks: mx.array, *, early14: bool = False) -> mx.array | None:
        seen_early14.append(bool(early14))
        return orig_pli(inputs_embeds, ple_toks, early14=early14)

    model._compute_pli_from_embeds = _spy_pli  # type: ignore[method-assign]

    o_proj_calls: list[int] = []
    q_proj_calls: list[int] = []
    for idx_l, ld in enumerate(model.layers):
        orig_o = ld["o_proj"]

        def _wrap_o(li: int, fn: Any) -> Any:
            def _fn(x: mx.array) -> mx.array:
                o_proj_calls.append(li)
                return fn(x)
            return _fn

        ld["o_proj"] = _wrap_o(idx_l, orig_o)
        if ld["q_proj"] is not None:
            orig_q = ld["q_proj"]

            def _wrap_q(li: int, fn: Any) -> Any:
                def _fn(x: mx.array) -> mx.array:
                    q_proj_calls.append(li)
                    return fn(x)
                return _fn

            ld["q_proj"] = _wrap_q(idx_l, orig_q)

    rng = np.random.default_rng(77)
    prompt_ids = [1, 2, 25, 26, 26, 26, 26, 27, 5, 8, 9, 10, 11, 6]  # l_sys=2, pre_len=11 (> window_size=8), last=6
    ple_ids = [0 if t == 26 else t for t in prompt_ids]
    embeds = mx.array(rng.normal(0.0, 0.5, (1, len(prompt_ids), 64)).astype(np.float32), dtype=mx.bfloat16)

    # 1. Single-doc slot prefill vs B=1 prefill_multimodal_b1 (both chunked at 6 so SWA ring & multi-chunk exercise!)
    pkv = model.prefill_prefix([1, 2])
    sc = model.make_slot_cache(pkv, batch_size=3, doc_cap_full=64, swa_ring_cap=16, kv_i8=False)
    pre_len = len(prompt_ids) - 3
    suf_emb = embeds[:, 2:-1, :]
    suf_ple = mx.array([ple_ids[2:-1]], dtype=mx.int32)

    seen_early14.clear()
    o_proj_calls.clear()
    q_proj_calls.clear()
    for t0 in range(0, pre_len, 6):
        t1 = min(pre_len, t0 + 6)
        model.forward_embeds_into_slots(
            suf_emb[:, t0:t1, :],
            suf_ple[:, t0:t1],
            sc,
            mx.array([2 + t0], dtype=mx.int32),
            mx.array([2], dtype=mx.int32),
            off_start=2 + t0,
        )

    assert seen_early14 == [True, True], f"Expected early14=True on every chunk, got {seen_early14}"
    assert q_proj_calls == [], f"Upper shared q_proj must NEVER run during prefill: {q_proj_calls}"
    assert all(li < model.first_kv_shared - 1 for li in o_proj_calls), (
        f"Expected only layers < first_kv_shared-1 ({model.first_kv_shared - 1}) to run o_proj, got {o_proj_calls}"
    )

    lg_slot, _ = model.forward_decode_step_slot(
        mx.array([[prompt_ids[-1]]], dtype=mx.int32),
        sc,
        mx.array([len(prompt_ids) - 1], dtype=mx.int32),
        mx.array([2], dtype=mx.int32),
        n_keep=1,
        return_logits=True,
    )

    bc_b1 = model.make_batch_cache(pkv, batch_size=1, doc_cap_full=64, swa_ring_cap=16)
    lg_b1, _ = model.prefill_multimodal_b1(prompt_ids[2:], embeds[:, 2:, :], bc_b1, image_token_id=26, chunk_sz=6)
    mx.eval(lg_slot, lg_b1)

    # Exact 0.0 ULP parity on all KV layers & all logits!
    assert float(mx.max(mx.abs(lg_slot.astype(mx.float32) - lg_b1.astype(mx.float32)))) == 0.0
    for i in range(model.first_kv_shared):
        ks = sc["layers"][i]["k"][2, :pre_len].reshape(pre_len, -1).astype(mx.float32)
        kb = bc_b1["layers"][i]["k"][0, :pre_len].reshape(pre_len, -1).astype(mx.float32)
        vs = sc["layers"][i]["v"][2, :pre_len].reshape(pre_len, -1).astype(mx.float32)
        vb = bc_b1["layers"][i]["v"][0, :pre_len].reshape(pre_len, -1).astype(mx.float32)
        assert float(mx.max(mx.abs(ks - kb))) == 0.0, f"Layer {i} K drift vs B=1"
        assert float(mx.max(mx.abs(vs - vb))) == 0.0, f"Layer {i} V drift vs B=1"

    # 2. Full-layer non-early-exit reference (computing all 6 layers including shared layers with early14=False) -> exact 0.0 ULP KV parity
    from fast_gemma4.kernels import fused_q_norm_rope_ragged, fused_qkv_packed_norm_rope

    sc_full = model.make_slot_cache(pkv, batch_size=1, doc_cap_full=64, swa_ring_cap=16, kv_i8=False)
    for t0 in range(0, pre_len, 6):
        t1 = min(pre_len, t0 + 6)
        lc = t1 - t0
        off_val = 2 + t0
        off_b = mx.array([off_val], dtype=mx.int32)
        off_meta = mx.array([off_val, lc], dtype=mx.int32)
        slot_zero = mx.array([0], dtype=mx.int32)
        s_idx_sc = mx.array([[0]], dtype=mx.int32)
        ns_swa_f, ns_full_f, meta_swa_f, meta_full_f = model._get_sdpa_meta(sc_full, lc)
        swa_slot, full_slot = model._precompute_scatter_pos(off_b, 2, 16, lc)
        h_f = suf_emb[:, t0:t1, :].astype(model.act_dtype)
        pli_f = orig_pli(h_f, suf_ple[:, t0:t1], early14=False)
        x_f = mx.fast.rms_norm(h_f, model.layers[0]["w_in"], model.eps)
        masks_f: dict[tuple[Any, ...], Any] = {}

        for i_l, ld in enumerate(model.layers):
            kv_idx = ld["prev_kv"]
            c_f = sc_full["layers"][kv_idx]
            n_q, n_kv = ld["n_q_heads"], ld["n_kv_heads"]
            if not ld["is_shared"]:
                pos_slot = swa_slot if c_f["ring"] else full_slot
                qkv = model._apply_qlinear(ld, "qkv_proj", x_f)
                q_r, k_r, v_n = fused_qkv_packed_norm_rope(
                    qkv, ld["w_qn"], ld["w_kn"], ld["inv_freq"], off_meta, model.eps, n_q=n_q, n_kv=n_kv
                )
                att_f = model._attend_slot_prefill_sdpa(
                    ld, c_f, q_r, k_r, v_n, pkv["k_sys"][kv_idx], pkv["v_sys"][kv_idx],
                    [off_val], slot_zero, 2, False, None, True, masks_f,
                )
                model._scatter_slot_kv(c_f, k_r, v_n, s_idx_sc, pos_slot, False)
            else:
                q_raw = model._apply_qlinear(ld, "q_proj", x_f)
                q_r = fused_q_norm_rope_ragged(q_raw, ld["w_qn"], ld["inv_freq"], off_b, model.eps, n_q=n_q)
                att_f = model._attend_slot_with_optional_sketch(
                    ld, c_f, q_r, pkv["k_sys"][kv_idx], pkv["v_sys"][kv_idx],
                    off_b, slot_zero, ns_full_f, ns_swa_f, meta_full_f, meta_swa_f, sc_full,
                )
            attn_out_f = model._apply_qlinear(ld, "o_proj", att_f)
            h_f, x_f = model._run_ffn_and_ple(h_f, attn_out_f, pli_f, i_l, ld)
        model._eval_doc_layers(sc_full["layers"], False)
        mx.eval(h_f, x_f)  # guard: allow-eval (force full-layer reference execution of shared layers)

    for i in range(model.first_kv_shared):
        ks = sc["layers"][i]["k"][2, :pre_len].astype(mx.float32)
        kf = sc_full["layers"][i]["k"][0, :pre_len].astype(mx.float32)
        vs = sc["layers"][i]["v"][2, :pre_len].astype(mx.float32)
        vf = sc_full["layers"][i]["v"][0, :pre_len].astype(mx.float32)
        assert float(mx.max(mx.abs(ks - kf))) == 0.0, f"Layer {i} K drift vs full-layer ref"
        assert float(mx.max(mx.abs(vs - vf))) == 0.0, f"Layer {i} V drift vs full-layer ref"


def test_forward_embeds_into_slots_bidirectional_vision_26b_parity_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify real bidirectional intra-image attention, unsplit chunks, 0 NaNs, and B=1 parity on 26B/31B configs."""
    import threading
    from types import SimpleNamespace
    import fast_gemma4.engine as eng_mod
    from fast_gemma4.engine import _compute_unsplit_vision_chunks

    # 1. Verify _compute_unsplit_vision_chunks NEVER splits a 280-tok image across chunk_sz=128 or overlapping spans
    vg_doc0 = np.full((600,), -1, dtype=np.int32)
    vg_doc0[10:290] = 0
    vg_doc1 = np.full((600,), -1, dtype=np.int32)
    vg_doc1[200:480] = 0
    chunks_ov = _compute_unsplit_vision_chunks([vg_doc0, vg_doc1], [600, 600], 600, eff_step=128)
    assert chunks_ov[0][0] == 0 and chunks_ov[-1][1] == 600
    for c_i in range(len(chunks_ov) - 1):
        assert chunks_ov[c_i][1] == chunks_ov[c_i + 1][0]
        bnd = chunks_ov[c_i][1]
        for vg in (vg_doc0, vg_doc1):
            if int(vg[bnd - 1]) >= 0:
                assert int(vg[bnd]) != int(vg[bnd - 1]), f"Image span split at boundary {bnd}!"

    def _make_vg(pids_suf: list[int], img_tid: int = 26) -> np.ndarray:
        vg = np.full((len(pids_suf),), -1, dtype=np.int32)
        g = -1
        in_g = False
        for idx_t, tid in enumerate(pids_suf):
            if tid == img_tid:
                if not in_g:
                    g += 1
                    in_g = True
                vg[idx_t] = g
            else:
                in_g = False
        return vg

    rng = np.random.default_rng(2026)

    # 2. Test BOTH standard 26B/31B (global_head_dim=128) AND keqv_v_only=True (global_head_dim=512, n_q=8, n_gkv=1)
    for tag, g_hd, n_q, n_kv, n_gkv in [
        ("26b_std", 128, 2, 1, 1),
        ("26b_vonly", 512, 8, 1, 1),
    ]:
        ckpt = _write_tiny_gemma4_vision_ckpt(
            tmp_path / tag,
            num_layers=4,
            num_kv_shared=0,
            ple_dim=0,
            use_bidirectional_vision=True,
            attention_k_eq_v=True,
            hidden_size=64,
            head_dim=128,
            global_head_dim=g_hd,
            n_q_heads=n_q,
            n_kv_heads=n_kv,
            n_global_kv_heads=n_gkv,
            sliding_window=16,
            seed=91 if tag == "26b_std" else 92,
        )
        m = FastGemma4Model(
            model_dir=ckpt,
            ple_mmap=False,
            ple_tier_profile="off",
            use_mpp=False,
            lm_head_mode="bf16_mpp",
            use_fused_softcap_argmax=False,
        )
        assert m.use_bidirectional_vision is True
        assert m.ple_dim == 0
        assert m.first_kv_shared == 4

        pkv = m.prefill_prefix([1, 2])
        # Fail-closed guard when vis_group_ids is omitted on use_bidirectional_vision=True
        sc_guard = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=64, swa_ring_cap=32, kv_i8=False)
        with pytest.raises(ValueError, match="vis_group_ids"):
            m.forward_embeds_into_slots(
                mx.zeros((1, 4, 64), dtype=mx.bfloat16),
                mx.zeros((1, 4), dtype=mx.int32),
                sc_guard,
                mx.array([2], dtype=mx.int32),
                mx.array([0], dtype=mx.int32),
            )

        # (a) Prove non-zero future-token influence inside image 0, ZERO cross-image future leak from image 1!
        # Suffix: [boi(25), img0 x6, eoi(27), text(5), boi(25), img1 x4, eoi(27), last(6)]
        p_two = [1, 2, 25] + [26] * 6 + [27, 5, 25] + [26] * 4 + [27, 6]
        vg_two = _make_vg(p_two[2:-1])
        emb_base = mx.array(rng.normal(0.0, 0.8, (1, len(p_two), 64)).astype(np.float32), dtype=mx.bfloat16)
        # Perturb ONLY last token of image 0 (suffix index 6 -> prompt index 8)
        emb_p_img0_np = np.asarray(emb_base.astype(mx.float32)).copy()
        emb_p_img0_np[0, 8, :] += 5.0
        emb_p_img0 = mx.array(emb_p_img0_np, dtype=mx.bfloat16)
        # Perturb ONLY last token of image 1 (suffix index 13 -> prompt index 15)
        emb_p_img1_np = np.asarray(emb_base.astype(mx.float32)).copy()
        emb_p_img1_np[0, 15, :] += 5.0
        emb_p_img1 = mx.array(emb_p_img1_np, dtype=mx.bfloat16)

        def _prefill_slot_one(emb_in: mx.array) -> tuple[mx.array, dict[str, Any]]:
            sc_l = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=64, swa_ring_cap=32, kv_i8=False)
            m.forward_embeds_into_slots(
                emb_in[:, 2:-1, :],
                mx.zeros((1, len(p_two) - 3), dtype=mx.int32),
                sc_l,
                mx.array([2], dtype=mx.int32),
                mx.array([0], dtype=mx.int32),
                vis_group_ids=vg_two,
                off_start=2,
            )
            lg_l, _ = m.forward_decode_step_slot(
                mx.array([[p_two[-1]]], dtype=mx.int32),
                sc_l,
                mx.array([len(p_two) - 1], dtype=mx.int32),
                mx.array([0], dtype=mx.int32),
                n_keep=1,
                return_logits=True,
            )
            mx.eval(lg_l)
            return lg_l, sc_l

        lg_a, sc_a = _prefill_slot_one(emb_base)
        lg_p0, sc_p0 = _prefill_slot_one(emb_p_img0)
        _, sc_p1 = _prefill_slot_one(emb_p_img1)

        # Layer 1 V at first token of image 0 (suffix pos 1): MUST change when img0 tail perturbed, MUST NOT change when img1 tail perturbed!
        inf_same_img = float(
            mx.max(mx.abs(sc_a["layers"][1]["v"][0, 1].astype(mx.float32) - sc_p0["layers"][1]["v"][0, 1].astype(mx.float32)))
        )
        inf_other_img = float(
            mx.max(mx.abs(sc_a["layers"][1]["v"][0, 1].astype(mx.float32) - sc_p1["layers"][1]["v"][0, 1].astype(mx.float32)))
        )
        assert inf_same_img > 1e-3, f"{tag}: expected non-zero bidirectional intra-image influence, got {inf_same_img}"
        assert inf_other_img == 0.0, f"{tag}: cross-image future leak detected: {inf_other_img}"

        # Compare against B=1 prefill_multimodal_b1
        bc_a = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=64, swa_ring_cap=32)
        lg_b1_a, _ = m.prefill_multimodal_b1(p_two[2:], emb_base[:, 2:, :], bc_a, image_token_id=26)
        mx.eval(lg_b1_a)
        assert bool(mx.all(mx.isfinite(lg_a))) and bool(mx.all(mx.isfinite(lg_p0)))
        if not sc_a.get("keqv_v_only", False):
            assert float(mx.max(mx.abs(lg_a.astype(mx.float32) - lg_b1_a.astype(mx.float32)))) == 0.0
        else:
            # v_only stores exact BF16 V matching B=1!
            for i_l in range(m.first_kv_shared):
                vs = sc_a["layers"][i_l]["v"][0, : len(p_two) - 3].reshape(-1).astype(mx.float32)
                vb = bc_a["layers"][i_l]["v"][0, : len(p_two) - 3].reshape(-1).astype(mx.float32)
                assert float(mx.max(mx.abs(vs - vb))) == 0.0

        # (b) Full 280-token image span (non-64-aligned total=290) -> 0 NaNs on Apple9 steel_attention & exact B=1 parity
        p_280 = [1, 2, 25] + [26] * 280 + [27, 5, 6, 7, 8, 9, 10]
        e_280 = mx.array(rng.normal(0.0, 0.4, (1, len(p_280), 64)).astype(np.float32), dtype=mx.bfloat16)
        vg_280 = _make_vg(p_280[2:-1])
        sc_280 = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=512, swa_ring_cap=512, kv_i8=False)
        m.forward_embeds_into_slots(
            e_280[:, 2:-1, :],
            mx.zeros((1, len(p_280) - 3), dtype=mx.int32),
            sc_280,
            mx.array([2], dtype=mx.int32),
            mx.array([0], dtype=mx.int32),
            vis_group_ids=vg_280,
            off_start=2,
        )
        lg_280, _ = m.forward_decode_step_slot(
            mx.array([[p_280[-1]]], dtype=mx.int32),
            sc_280,
            mx.array([len(p_280) - 1], dtype=mx.int32),
            mx.array([0], dtype=mx.int32),
            n_keep=1,
            return_logits=True,
        )
        bc_280 = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=512, swa_ring_cap=512)
        lg_280_b1, _ = m.prefill_multimodal_b1(p_280[2:], e_280[:, 2:, :], bc_280, image_token_id=26)
        mx.eval(lg_280, lg_280_b1)
        assert bool(mx.all(mx.isfinite(lg_280))), f"{tag}: NaN/Inf on 280-tok bidirectional image span"
        if not sc_280.get("keqv_v_only", False):
            assert float(mx.max(mx.abs(lg_280.astype(mx.float32) - lg_280_b1.astype(mx.float32)))) == 0.0
        else:
            for i_l in range(m.first_kv_shared):
                vs = sc_280["layers"][i_l]["v"][0, : len(p_280) - 3].reshape(-1).astype(mx.float32)
                vb = bc_280["layers"][i_l]["v"][0, : len(p_280) - 3].reshape(-1).astype(mx.float32)
                assert float(mx.max(mx.abs(vs - vb))) == 0.0

        # Also check kv_i8=True on 280-tok image span produces 0 NaNs
        sc_280_i8 = m.make_slot_cache(pkv, batch_size=1, doc_cap_full=512, swa_ring_cap=512, kv_i8=True)
        m.forward_embeds_into_slots(
            e_280[:, 2:-1, :],
            mx.zeros((1, len(p_280) - 3), dtype=mx.int32),
            sc_280_i8,
            mx.array([2], dtype=mx.int32),
            mx.array([0], dtype=mx.int32),
            vis_group_ids=vg_280,
            off_start=2,
        )
        lg_280_i8, _ = m.forward_decode_step_slot(
            mx.array([[p_280[-1]]], dtype=mx.int32),
            sc_280_i8,
            mx.array([len(p_280) - 1], dtype=mx.int32),
            mx.array([0], dtype=mx.int32),
            n_keep=1,
            return_logits=True,
        )
        mx.eval(lg_280_i8)
        assert bool(mx.all(mx.isfinite(lg_280_i8))), f"{tag}: kv_i8 NaN/Inf on 280-tok image span"

        # (c) End-to-end FastGemma4Engine.generate_batch on 26b_std with ragged B=2 different image spans!
        if tag == "26b_std":
            eng = object.__new__(FastGemma4Engine)
            eng._gpu_lock = threading.Lock()
            eng._is_low_ram = True
            eng.default_max_b_slots = 16
            eng.model = m
            eng.get_prefix_kv = lambda sys_ids: m.prefill_prefix(sys_ids)  # type: ignore[method-assign]
            eng.tokenizer = SimpleNamespace(
                stop_token_ids=frozenset({1}),
                decode=lambda ids, skip_special_tokens=True: '{"ok":true}',
            )  # type: ignore[assignment]

            vf_0 = mx.array(rng.normal(0.0, 0.7, (6, 64)).astype(np.float32), dtype=mx.bfloat16)
            vf_1 = mx.array(rng.normal(0.0, 0.7, (4, 64)).astype(np.float32), dtype=mx.bfloat16)
            vf_list = [vf_0, vf_1]

            class _FakeVis26B:
                cfg = SimpleNamespace(
                    boi_token_id=25,
                    image_token_id=26,
                    eoi_token_id=27,
                    default_output_length=6,
                    patch_size=4,
                    pooling_kernel_size=1,
                )

                def encode_images(self, vinputs, batch_size=8):
                    return [vf_list[i] for i in range(len(vinputs))]

            eng._ensure_vision_model = lambda: _FakeVis26B()  # type: ignore[method-assign]
            # Doc 0: 6 image tokens starting at idx 3; Doc 1: extra text token + 4 image tokens starting at idx 4
            exp_map = {
                "doc0": ([1, 2, 25] + [26] * 6 + [27, 5, 6], [(3, 9)]),
                "doc1": ([1, 2, 3, 25] + [26] * 4 + [27, 7, 8, 9, 10], [(4, 8)]),
            }
            eng._expand_multimodal_prompt_ids = lambda p, cnts, **_kw: exp_map[p]  # type: ignore[method-assign]

            seen_batch_lg: list[mx.array] = []

            def _roll_exec(mod, _stops, _g, pkv_in, tagged_sufs, **kw):
                sc_r = mod.make_slot_cache(
                    pkv_in,
                    batch_size=int(kw["b_slots"]),
                    doc_cap_full=int(kw["doc_cap_full"]),
                    swa_ring_cap=int(kw["swa_ring_cap"]),
                    kv_i8=False,
                )
                lg_r, am_r, _ = mod.prefill_slots_lazy_lg(
                    tagged_sufs, list(range(len(tagged_sufs))), sc_r, return_logits=True
                )
                mx.eval(lg_r, am_r)
                seen_batch_lg.append(lg_r)
                return {
                    "gen_toks": [[5] for _ in tagged_sufs],
                    "prefill_sec": 0.01,
                    "decode_sec": 0.01,
                    "tot_out_tok": len(tagged_sufs),
                    "ff_tokens": 0,
                }

            monkeypatch.setattr(eng_mod, "run_decode_rolling", _roll_exec)
            im_a = np.zeros((16, 16, 3), dtype=np.uint8)
            res = eng.generate_batch(["doc0", "doc1"], images_list=[[im_a], [im_a]], max_tokens=16, batch_size=4)
            assert res.stats["multimodal_rolling"] is True
            assert len(seen_batch_lg) == 1
            lg_pair = seen_batch_lg[0]
            assert bool(mx.all(mx.isfinite(lg_pair)))

            # Verify each doc in the ragged B=2 batch matches independent B=1 prefill_multimodal_b1 (strictly bidirectional!)
            for d_i, (p_key, vf_d) in enumerate([("doc0", vf_0), ("doc1", vf_1)]):
                full_ids_d, spans_d = exp_map[p_key]
                txt_ids_d = [0 if t == 26 else t for t in full_ids_d]
                be_d = m.embed_tokens(mx.array([txt_ids_d], dtype=mx.int32)) * m.embed_scale
                s0_d, s1_d = spans_d[0]
                fe_d = mx.concatenate([be_d[:, :s0_d, :], vf_d[None, :, :].astype(be_d.dtype), be_d[:, s1_d:, :]], axis=1)
                bc_d = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=64, swa_ring_cap=32)
                lg_ref_d, _ = m.prefill_multimodal_b1(full_ids_d[2:], fe_d[:, 2:, :], bc_d, image_token_id=26)
                mx.eval(lg_ref_d)
                # At most 1-2 BF16 ULPs from B=2 vs B=1 GEMM tiling, far below causal corruption (>0.5)!
                diff_d = float(mx.max(mx.abs(lg_pair[d_i : d_i + 1].astype(mx.float32) - lg_ref_d.astype(mx.float32))))
                assert diff_d <= 2e-2, f"Ragged B=2 doc {d_i} drifted from B=1 bidirectional ref: {diff_d}"
                assert int(mx.argmax(lg_pair[d_i, 0]).item()) == int(mx.argmax(lg_ref_d[0, 0]).item())


def test_forward_embeds_into_slots_review_regressions_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression coverage for P1/P2 review findings on `forward_embeds_into_slots` and `_build_vision_sdpa_mask`:
      (a) Non-uniform `off_b >= window_size - 1` SWA bidirectional mask cache key collision (1D & 2D `vis_group_ids`).
      (b) `l_q > swa_cap` SWA ring scatter tail-slice determinism (zero duplicate-index Metal GPU scatter race).
      (c) `prior_len > swa_cap` SWA ring wrap-around with `l_sys > 0` during multi-chunk prefill.
      (d) Multi-chunk (`s0 > 0`) on `26b_vonly` (`keqv_v_only=True`) exercising `reconstruct_k_from_v_norm` (BF16 & INT8).
      (e) Empty 1D `vis_group_ids` (`np.array([], dtype=np.int32)`) without `IndexError`.
      (f) `off_start` consistency across `_precompute_scatter_pos`, RoPE, and final `kv_proj_only` layer.
    """
    rng = np.random.default_rng(31415)

    # --- Build tiny bidirectional vision model (window_size=8, swa_ring_cap=8) for (a), (b), (c), (e), (f) ---
    ckpt_std = _write_tiny_gemma4_vision_ckpt(
        tmp_path / "reg_bidir_std",
        num_layers=4,
        num_kv_shared=0,
        ple_dim=0,
        use_bidirectional_vision=True,
        attention_k_eq_v=True,
        hidden_size=64,
        head_dim=128,
        global_head_dim=128,
        n_q_heads=2,
        n_kv_heads=1,
        n_global_kv_heads=1,
        sliding_window=8,
        seed=101,
    )
    m = FastGemma4Model(
        model_dir=ckpt_std,
        ple_mmap=False,
        ple_tier_profile="off",
        use_mpp=False,
        lm_head_mode="bf16_mpp",
        use_fused_softcap_argmax=False,
    )
    pkv_l3 = m.prefill_prefix([1, 2, 3])  # l_sys = 3

    # (a) Non-uniform off_b >= window_size - 1 with 1D & 2D vis_group_ids (P1 #1 SWA mask key collision)
    # window_size = 8 -> off_val=10 and off_val=14 BOTH have off_val - t_start == 7!
    # Suffix positions: [0..18). Put image group 0 at [7..11) (overlaps row 0 chunk [7..11)) and text at [11..15) (row 1 chunk).
    vg_1d = np.full((18,), -1, dtype=np.int32)
    vg_1d[7:11] = 0
    vg_2d = np.stack([vg_1d, np.full((18,), -1, dtype=np.int32)], axis=0)
    vg_2d[1, 11:15] = 0

    emb_pre_0 = mx.array(rng.normal(0.0, 0.7, (1, 7, 64)).astype(np.float32), dtype=mx.bfloat16)
    emb_pre_1 = mx.array(rng.normal(0.0, 0.7, (1, 11, 64)).astype(np.float32), dtype=mx.bfloat16)
    emb_chk_0 = mx.array(rng.normal(0.0, 0.7, (1, 4, 64)).astype(np.float32), dtype=mx.bfloat16)
    emb_chk_1 = mx.array(rng.normal(0.0, 0.7, (1, 4, 64)).astype(np.float32), dtype=mx.bfloat16)
    emb_chk_b2 = mx.concatenate([emb_chk_0, emb_chk_1], axis=0)
    ple_zero_4 = mx.zeros((2, 4), dtype=mx.int32)

    for vg_case, vg_r0, vg_r1 in [
        (vg_1d, vg_1d, vg_1d),
        (vg_2d, vg_2d[0], vg_2d[1]),
    ]:
        # Batched non-uniform off_b=[3+7=10, 3+11=14]
        sc_b2 = m.make_slot_cache(pkv_l3, batch_size=2, doc_cap_full=64, swa_ring_cap=16, kv_i8=False)
        m.forward_embeds_into_slots(
            emb_pre_0, mx.zeros((1, 7), dtype=mx.int32), sc_b2,
            mx.array([3], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_r0,
        )
        m.forward_embeds_into_slots(
            emb_pre_1, mx.zeros((1, 11), dtype=mx.int32), sc_b2,
            mx.array([3], dtype=mx.int32), mx.array([1], dtype=mx.int32), vis_group_ids=vg_r1,
        )
        m.forward_embeds_into_slots(
            emb_chk_b2, ple_zero_4, sc_b2,
            mx.array([10, 14], dtype=mx.int32), mx.array([0, 1], dtype=mx.int32), vis_group_ids=vg_case,
        )
        m._eval_doc_layers(sc_b2["layers"], False)

        # Independent B=1 references
        sc_r0 = m.make_slot_cache(pkv_l3, batch_size=1, doc_cap_full=64, swa_ring_cap=16, kv_i8=False)
        m.forward_embeds_into_slots(
            emb_pre_0, mx.zeros((1, 7), dtype=mx.int32), sc_r0,
            mx.array([3], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_r0,
        )
        m.forward_embeds_into_slots(
            emb_chk_0, mx.zeros((1, 4), dtype=mx.int32), sc_r0,
            mx.array([10], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_r0,
        )
        m._eval_doc_layers(sc_r0["layers"], False)

        sc_r1 = m.make_slot_cache(pkv_l3, batch_size=1, doc_cap_full=64, swa_ring_cap=16, kv_i8=False)
        m.forward_embeds_into_slots(
            emb_pre_1, mx.zeros((1, 11), dtype=mx.int32), sc_r1,
            mx.array([3], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_r1,
        )
        m.forward_embeds_into_slots(
            emb_chk_1, mx.zeros((1, 4), dtype=mx.int32), sc_r1,
            mx.array([14], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_r1,
        )
        m._eval_doc_layers(sc_r1["layers"], False)

        # Layer 1 (after SWA layer 0!) MUST match independent B=1 tightly (zero SWA mask collision!)
        d0_k = float(mx.max(mx.abs(sc_b2["layers"][1]["k"][0, 7:11].astype(mx.float32) - sc_r0["layers"][1]["k"][0, 7:11].astype(mx.float32))))
        d1_k = float(mx.max(mx.abs(sc_b2["layers"][1]["k"][1, 11:15].astype(mx.float32) - sc_r1["layers"][1]["k"][0, 11:15].astype(mx.float32))))
        assert d0_k <= 2e-2, f"Row 0 SWA bidirectional mismatch: {d0_k}"
        assert d1_k <= 2e-2, f"Row 1 SWA bidirectional mask key collision: {d1_k}"

    # (b) l_q > swa_cap SWA ring scatter determinism (P1 #2 Metal duplicate-index scatter race)
    # swa_ring_cap=8, l_q=20 (> 8): scatter only tail 8 tokens -> deterministic & bit-exact across 10 repeats!
    emb_20 = mx.array(rng.normal(0.0, 0.6, (1, 20, 64)).astype(np.float32), dtype=mx.bfloat16)
    vg_20 = np.full((20,), -1, dtype=np.int32)
    vg_20[2:18] = 0
    # Reference: single-chunk prefill on a non-wrapping ring (swa_ring_cap=32) -> take tail 8 positions [12..20) mapped & 7
    sc_nowrap = m.make_slot_cache(pkv_l3, batch_size=1, doc_cap_full=64, swa_ring_cap=32, kv_i8=False)
    m.forward_embeds_into_slots(
        emb_20, mx.zeros((1, 20), dtype=mx.int32), sc_nowrap,
        mx.array([3], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_20, off_start=3,
    )
    m._eval_doc_layers(sc_nowrap["layers"], False)
    expected_ring_slots = [pos & 7 for pos in range(12, 20)]

    for _rep in range(10):
        sc_wrap = m.make_slot_cache(pkv_l3, batch_size=1, doc_cap_full=64, swa_ring_cap=8, kv_i8=False)
        m.forward_embeds_into_slots(
            emb_20, mx.zeros((1, 20), dtype=mx.int32), sc_wrap,
            mx.array([3], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_20, off_start=3,
        )
        m._eval_doc_layers(sc_wrap["layers"], False)
        for i_l, c_w in enumerate(sc_wrap["layers"]):
            if c_w["ring"]:
                for pos, r_slot in zip(range(12, 20), expected_ring_slots):
                    dk = float(mx.max(mx.abs(c_w["k"][0, r_slot].astype(mx.float32) - sc_nowrap["layers"][i_l]["k"][0, pos].astype(mx.float32))))
                    dv = float(mx.max(mx.abs(c_w["v"][0, r_slot].astype(mx.float32) - sc_nowrap["layers"][i_l]["v"][0, pos].astype(mx.float32))))
                    assert dk == 0.0 and dv == 0.0, f"SWA ring scatter race at layer {i_l} pos={pos} slot={r_slot}: dk={dk} dv={dv}"

    # (c) prior_len > swa_cap SWA wrap-around with l_sys > 0 during multi-chunk prefill
    # l_sys=3, window_size=8, swa_ring_cap=8, pre_len=18 across 3 chunks [0:6], [6:12], [12:18] (chunk 2 has prior_len=12 > 8!)
    p_wrap = [1, 2, 3, 4, 25, 26, 26, 26, 27, 5, 6, 7, 8, 9, 25, 26, 26, 26, 27, 10, 11, 12]  # total 22, suf 19, pre 18
    e_wrap = mx.array(rng.normal(0.0, 0.5, (1, len(p_wrap), 64)).astype(np.float32), dtype=mx.bfloat16)
    vg_wrap = np.full((18,), -1, dtype=np.int32)
    vg_wrap[2:5] = 0
    vg_wrap[12:15] = 1
    sc_mc = m.make_slot_cache(pkv_l3, batch_size=1, doc_cap_full=64, swa_ring_cap=8, kv_i8=False)
    sc_mc_nowrap = m.make_slot_cache(pkv_l3, batch_size=1, doc_cap_full=64, swa_ring_cap=32, kv_i8=False)
    for t0, t1 in [(0, 6), (6, 12), (12, 18)]:
        m.forward_embeds_into_slots(
            e_wrap[:, 3 + t0 : 3 + t1, :], mx.zeros((1, t1 - t0), dtype=mx.int32), sc_mc,
            mx.array([3 + t0], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_wrap, off_start=3 + t0,
        )
        m.forward_embeds_into_slots(
            e_wrap[:, 3 + t0 : 3 + t1, :], mx.zeros((1, t1 - t0), dtype=mx.int32), sc_mc_nowrap,
            mx.array([3 + t0], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_wrap, off_start=3 + t0,
        )
    lg_mc, _ = m.forward_decode_step_slot(
        mx.array([[p_wrap[-1]]], dtype=mx.int32), sc_mc,
        mx.array([len(p_wrap) - 1], dtype=mx.int32), mx.array([0], dtype=mx.int32), n_keep=1, return_logits=True,
    )
    lg_mc_nw, _ = m.forward_decode_step_slot(
        mx.array([[p_wrap[-1]]], dtype=mx.int32), sc_mc_nowrap,
        mx.array([len(p_wrap) - 1], dtype=mx.int32), mx.array([0], dtype=mx.int32), n_keep=1, return_logits=True,
    )
    bc_mc = m.make_batch_cache(pkv_l3, batch_size=1, doc_cap_full=64, swa_ring_cap=8)
    lg_mc_b1, _ = m.prefill_multimodal_b1(p_wrap[3:], e_wrap[:, 3:, :], bc_mc, image_token_id=26, chunk_sz=6)
    mx.eval(lg_mc, lg_mc_nw, lg_mc_b1)
    # Exact 0.0 ULP parity between wrapping ring (swa_ring_cap=8, prior_len=12) and non-wrapping ring (swa_ring_cap=32)
    assert float(mx.max(mx.abs(lg_mc.astype(mx.float32) - lg_mc_nw.astype(mx.float32)))) == 0.0
    # Matches single-chunk prefill_multimodal_b1 (with swa_ring_cap=8 tail-slice) within BF16 GEMM tiling tolerance
    assert float(mx.max(mx.abs(lg_mc.astype(mx.float32) - lg_mc_b1.astype(mx.float32)))) <= 2e-2
    assert int(mx.argmax(lg_mc[0, 0]).item()) == int(mx.argmax(lg_mc_b1[0, 0]).item())

    # (d) Multi-chunk (s0 > 0) on 26b_vonly (keqv_v_only=True) exercising reconstruct_k_from_v_norm (BF16 & kv_i8=True)
    ckpt_vo = _write_tiny_gemma4_vision_ckpt(
        tmp_path / "reg_26b_vonly_mc",
        num_layers=4,
        num_kv_shared=0,
        ple_dim=0,
        use_bidirectional_vision=True,
        attention_k_eq_v=True,
        hidden_size=64,
        head_dim=128,
        global_head_dim=512,
        n_q_heads=8,
        n_kv_heads=1,
        n_global_kv_heads=1,
        sliding_window=16,
        seed=102,
    )
    m_vo = FastGemma4Model(
        model_dir=ckpt_vo,
        ple_mmap=False,
        ple_tier_profile="off",
        use_mpp=False,
        lm_head_mode="bf16_mpp",
        use_fused_softcap_argmax=False,
    )
    pkv_vo = m_vo.prefill_prefix([1, 2])
    p_vo = [1, 2, 25] + [26] * 6 + [27, 5, 25] + [26] * 6 + [27, 6, 7, 8]  # total 22, suf 20, pre 19
    e_vo = mx.array(rng.normal(0.0, 0.5, (1, len(p_vo), 64)).astype(np.float32), dtype=mx.bfloat16)
    vg_vo = np.full((19,), -1, dtype=np.int32)
    vg_vo[1:7] = 0
    vg_vo[10:16] = 1

    # Two-buffer reference on the IDENTICAL 2 chunks [(0, 9), (9, 19)] isolates reconstruct_k_from_v_norm at s0=9 > 0!
    sc_vo_2buf = m_vo.make_slot_cache(pkv_vo, batch_size=1, doc_cap_full=64, swa_ring_cap=32, kv_i8=False, keqv_v_only=False)
    assert sc_vo_2buf.get("keqv_v_only", False) is False
    for t0, t1 in [(0, 9), (9, 19)]:
        m_vo.forward_embeds_into_slots(
            e_vo[:, 2 + t0 : 2 + t1, :], mx.zeros((1, t1 - t0), dtype=mx.int32), sc_vo_2buf,
            mx.array([2 + t0], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_vo, off_start=2 + t0,
        )
    m_vo._eval_doc_layers(sc_vo_2buf["layers"], False)

    # Multi-chunk [(0, 9), (9, 19)] hits s0=9 > 0 -> reconstruct_k_from_v_norm on both BF16 and kv_i8=True!
    import fast_gemma4.model as model_mod

    reconstruct_calls: list[int] = []
    orig_recon = model_mod.reconstruct_k_from_v_norm

    def _spy_recon(*args: Any, **kwargs: Any) -> mx.array:
        reconstruct_calls.append(int(args[0].shape[-2]))
        return orig_recon(*args, **kwargs)

    monkeypatch.setattr(model_mod, "reconstruct_k_from_v_norm", _spy_recon)
    lg_vo_2buf, _ = m_vo.forward_decode_step_slot(
        mx.array([[p_vo[-1]]], dtype=mx.int32), sc_vo_2buf,
        mx.array([len(p_vo) - 1], dtype=mx.int32), mx.array([0], dtype=mx.int32), n_keep=1, return_logits=True,
    )
    mx.eval(lg_vo_2buf)

    for use_i8 in (False, True):
        reconstruct_calls.clear()
        sc_vo_mc = m_vo.make_slot_cache(pkv_vo, batch_size=1, doc_cap_full=64, swa_ring_cap=32, kv_i8=use_i8)
        assert sc_vo_mc.get("keqv_v_only", False) is True
        for t0, t1 in [(0, 9), (9, 19)]:
            m_vo.forward_embeds_into_slots(
                e_vo[:, 2 + t0 : 2 + t1, :], mx.zeros((1, t1 - t0), dtype=mx.int32), sc_vo_mc,
                mx.array([2 + t0], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=vg_vo, off_start=2 + t0,
            )
        assert reconstruct_calls == [9], f"Expected reconstruct_k_from_v_norm(s0=9) call, got {reconstruct_calls}"
        lg_vo_mc, _ = m_vo.forward_decode_step_slot(
            mx.array([[p_vo[-1]]], dtype=mx.int32), sc_vo_mc,
            mx.array([len(p_vo) - 1], dtype=mx.int32), mx.array([0], dtype=mx.int32), n_keep=1, return_logits=True,
        )
        mx.eval(lg_vo_mc)
        assert bool(mx.all(mx.isfinite(lg_vo_mc))), f"v_only multi-chunk kv_i8={use_i8} produced NaN/Inf"
        if not use_i8:
            # BF16 v_only multi-chunk V cache must match two-buffer multi-chunk reference within reconstruct_k BF16 rounding
            for i_l in range(m_vo.first_kv_shared):
                a_v = np.asarray(sc_vo_mc["layers"][i_l]["v"][0, :19].astype(mx.float32)).reshape(-1)
                b_v = np.asarray(sc_vo_2buf["layers"][i_l]["v"][0, :19].astype(mx.float32)).reshape(-1)
                cos_v = float(np.dot(a_v, b_v) / (np.linalg.norm(a_v) * np.linalg.norm(b_v) + 1e-12))
                rel_l1_v = float(np.mean(np.abs(a_v - b_v)) / (np.mean(np.abs(b_v)) + 1e-12))
                assert cos_v >= 0.9999 and rel_l1_v <= 1e-2, f"v_only layer {i_l} V drifted: cos={cos_v} rel_l1={rel_l1_v}"
            assert int(mx.argmax(lg_vo_mc[0, 0]).item()) == int(mx.argmax(lg_vo_2buf[0, 0]).item())

    # (e) Empty 1D vis_group_ids (P2 #4 IndexError fix)
    empty_vg = np.array([], dtype=np.int32)
    for is_full_f in (True, False):
        m_empty = m._build_vision_sdpa_mask(0, 6, -3, 9, empty_vg, is_full=is_full_f)
        m_allneg = m._build_vision_sdpa_mask(0, 6, -3, 9, np.full((6,), -1, dtype=np.int32), is_full=is_full_f)
        mx.eval(m_empty, m_allneg)
        assert np.array_equal(np.asarray(m_empty.astype(mx.float32)), np.asarray(m_allneg.astype(mx.float32)))

    sc_emp = m.make_slot_cache(pkv_l3, batch_size=1, doc_cap_full=64, swa_ring_cap=16, kv_i8=False)
    sc_neg = m.make_slot_cache(pkv_l3, batch_size=1, doc_cap_full=64, swa_ring_cap=16, kv_i8=False)
    e_txt = mx.array(rng.normal(0.0, 0.5, (1, 6, 64)).astype(np.float32), dtype=mx.bfloat16)
    m.forward_embeds_into_slots(
        e_txt, mx.zeros((1, 6), dtype=mx.int32), sc_emp,
        mx.array([3], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=empty_vg, off_start=3,
    )
    m.forward_embeds_into_slots(
        e_txt, mx.zeros((1, 6), dtype=mx.int32), sc_neg,
        mx.array([3], dtype=mx.int32), mx.array([0], dtype=mx.int32), vis_group_ids=np.full((6,), -1, dtype=np.int32), off_start=3,
    )
    m._eval_doc_layers(sc_emp["layers"], False)
    m._eval_doc_layers(sc_neg["layers"], False)
    for i_l in range(m.first_kv_shared):
        assert float(mx.max(mx.abs(sc_emp["layers"][i_l]["k"][0, :6].astype(mx.float32) - sc_neg["layers"][i_l]["k"][0, :6].astype(mx.float32)))) == 0.0

    # (f) off_start consistency (P1 #3 split-brain fix): eff_off_b = full((B,), off_start) governs ALL layers & scatter
    sc_os_a = m.make_slot_cache(pkv_l3, batch_size=2, doc_cap_full=64, swa_ring_cap=16, kv_i8=False)
    sc_os_b = m.make_slot_cache(pkv_l3, batch_size=2, doc_cap_full=64, swa_ring_cap=16, kv_i8=False)
    e_os = mx.array(rng.normal(0.0, 0.5, (2, 4, 64)).astype(np.float32), dtype=mx.bfloat16)
    vg_os = np.full((10,), -1, dtype=np.int32)
    m.forward_embeds_into_slots(
        e_os, mx.zeros((2, 4), dtype=mx.int32), sc_os_a,
        mx.array([3, 3], dtype=mx.int32), mx.array([0, 1], dtype=mx.int32), vis_group_ids=vg_os, off_start=3,
    )
    # Even if a buggy caller passes a mismatched off_b alongside off_start=3, eff_off_b prevents layer split-brain!
    m.forward_embeds_into_slots(
        e_os, mx.zeros((2, 4), dtype=mx.int32), sc_os_b,
        mx.array([99, 100], dtype=mx.int32), mx.array([0, 1], dtype=mx.int32), vis_group_ids=vg_os, off_start=3,
    )
    m._eval_doc_layers(sc_os_a["layers"], False)
    m._eval_doc_layers(sc_os_b["layers"], False)
    for i_l in range(m.first_kv_shared):
        assert float(mx.max(mx.abs(sc_os_a["layers"][i_l]["k"][:, :4].astype(mx.float32) - sc_os_b["layers"][i_l]["k"][:, :4].astype(mx.float32)))) == 0.0
        assert float(mx.max(mx.abs(sc_os_a["layers"][i_l]["v"][:, :4].astype(mx.float32) - sc_os_b["layers"][i_l]["v"][:, :4].astype(mx.float32)))) == 0.0


