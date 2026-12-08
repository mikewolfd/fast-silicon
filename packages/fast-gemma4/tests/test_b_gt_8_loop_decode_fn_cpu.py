"""CPU regression tests for `fs-n0xa`: `decode_fn=self._loop_decode_fn()` across all `FastGemma4Engine` decode sites."""

from __future__ import annotations

from collections import OrderedDict
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_gemma4.engine as eng_mod
from fast_gemma4.engine import FastGemma4Engine
from fast_gemma4.speculative import run_decode_rolling


def _build_structural_vocab() -> tuple[int, int, int, dict[int, str], dict[str, list[int]], list[int]]:
    vocab_n = 64
    eos_id = 0
    alt_tok = 60
    tok_map: dict[int, str] = {
        0: "",
        1: "<bos>",
        2: " ",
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
    benign_seqs = {
        "latex": [
            10, 11, 12, 13, 14,
            10, 11, 12, 13, 15,
            10, 11, 12, 13, 16,
            10, 11, 12, 13, 17,
            10, 11, 12, 13, 18,
            eos_id,
        ],
        "markdown_table": [
            20, 21, 20, 22, 23,
            20, 21, 20, 22, 24,
            20, 21, 20, 22, 25,
            20, 21, 20, 22, 26,
            20, 21, 20, 22, 27,
            eos_id,
        ],
        "python_code": [
            35, 36, 37, 38, 23,
            35, 36, 37, 38, 24,
            35, 36, 37, 38, 25,
            35, 36, 37, 38, 26,
            35, 36, 37, 38, 27,
            eos_id,
        ],
    }
    prose_loop = [
        40, 41, 42, 43, 44,
        40, 41, 42, 43, 45,
        40, 41, 42, 43, 46,
        40, 41, 42, 43, 47,
        40, 41, 42, 43, 48,
        eos_id,
    ]
    return vocab_n, eos_id, alt_tok, tok_map, benign_seqs, prose_loop


class _MiniTokenizer:
    bos_token_id = 1
    stop_token_ids = frozenset({0})

    def __init__(self, tok_map: dict[int, str]) -> None:
        self._tok_map = tok_map

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return "".join(self._tok_map.get(int(t), "") for t in ids)

    def format_chat(self, msgs: list[dict[str, Any]], **kw: Any) -> str:
        _ = kw
        return str(msgs[-1]["content"])

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        # Encode short prompt string deterministically into distinct small token IDs.
        return [1, 2] + [10 + (ord(c) % 8) for c in text[:8]]

    def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[list[int]]:
        return [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]


def _make_bare_engine(model: Any, tokenizer: Any) -> FastGemma4Engine:
    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.model = model
    eng.tokenizer = tokenizer
    eng.default_mode = "gpu"
    eng.profile = "auto"
    eng.ane_available = False
    eng.ane_ring_variant = "fp16"
    eng._ane_ring_variant_requested = "fp16"
    eng.default_max_b_slots = 64
    eng.max_prefix_cache = 4
    eng.prefix_tree = None
    eng._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": 0}
    eng._gpu_lock = threading.Lock()
    eng._grammar_cache = {}
    eng._ane_workers = OrderedDict()
    eng._ane_rings = OrderedDict()
    eng._prefix_ane_tree_keys = {}
    eng._prefix_eviction_callbacks = []
    eng._is_low_ram = False
    eng._allow_ane_on_low_ram = False
    eng._kv_i8_requested = False
    eng.mtp_drafter = None
    eng._mtp_drafter_auto = False
    eng._mtp_drafter_auto_attempted = True
    eng._host_hw = None
    eng.silicon_policy = None
    return eng


def test_all_six_engine_decode_call_sites_pass_loop_decode_fn_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit all 6 formerly-missing `FastGemma4Engine` call sites pass callable `decode_fn` when `grammar=None`."""
    _, _, _, tok_map, _, _ = _build_structural_vocab()
    tok = _MiniTokenizer(tok_map)

    class _StubModel:
        window_size = 512
        kv_i8 = False
        kv_i8_mode = "explicit"
        hidden_size = 16
        embed_scale = 1.0
        new_to_old = np.arange(64, dtype=np.int32)
        old_to_new = np.arange(64, dtype=np.int32)
        # Intentionally NO `.tokenizer` attribute (matching real FastGemma4Model).

        def embed_tokens(self, x: mx.array) -> mx.array:
            return mx.zeros((int(x.shape[0]), int(x.shape[1]), 16), dtype=mx.float32)

        def prefill_prefix(self, sys_ids: Any) -> dict[str, Any]:
            return {"l_sys": len(sys_ids), "k_sys": [], "v_sys": []}

        def make_batch_cache(self, pkv: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            return {"l_sys": int(pkv["l_sys"]), "layers": [], "swa_cap": 512}

        def prefill_suffix_batch(self, sufs: list[list[int]], _cache: dict[str, Any], **_kw: Any) -> tuple[mx.array, mx.array]:
            b = len(sufs)
            return mx.zeros((b, 1, 64), dtype=mx.float32), mx.array([len(s) for s in sufs], dtype=mx.int32)

        def prefill_multimodal_b1(self, prefill_ids: list[int], _emb: Any, _cache: Any, **_kw: Any) -> tuple[mx.array, mx.array]:
            return mx.zeros((1, 1, 64), dtype=mx.float32), mx.array([len(prefill_ids)], dtype=mx.int32)

        def prefill_slots_lazy_lg(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("not expected in stubbed decode")

    eng = _make_bare_engine(_StubModel(), tok)
    seen: list[tuple[str, Any]] = []

    def _fake_batch(_m: Any, _s: Any, _g: Any, _lg: Any, _ob: Any, _c: Any, B: int, **kw: Any) -> dict[str, Any]:
        seen.append(("batch", kw.get("decode_fn")))
        return {"decode_sec": 0.01, "gen_toks": [[10] for _ in range(B)], "tot_out_tok": B, "ff_tokens": 0}

    def _fake_pl(_m: Any, _s: Any, _g: Any, _lg: Any, _ob: Any, _c: Any, _wp: Any, B: int, **kw: Any) -> dict[str, Any]:
        seen.append(("prompt_lookup", kw.get("decode_fn")))
        return {"decode_sec": 0.01, "gen_toks": [[10] for _ in range(B)], "tot_out_tok": B, "ff_tokens": 0}

    def _fake_roll(_m: Any, _s: Any, _g: Any, _pkv: Any, sufs: Any, **kw: Any) -> dict[str, Any]:
        seen.append(("rolling", kw.get("decode_fn")))
        n = len(sufs)
        return {
            "prefill_sec": 0.01,
            "decode_sec": 0.01,
            "gen_toks": [[10] for _ in range(n)],
            "tot_out_tok": n,
            "llm_steps": 1,
            "ff_early14_steps": 0,
            "ff_tokens": 0,
            "mask_fallbacks": 0,
        }

    monkeypatch.setattr(eng_mod, "run_decode_batch", _fake_batch)
    monkeypatch.setattr(eng_mod, "run_decode_prompt_lookup", _fake_pl)
    monkeypatch.setattr(eng_mod, "run_decode_rolling", _fake_roll)

    # Site 1: _generate_multimodal -> run_decode_batch
    monkeypatch.setattr(
        eng,
        "_prepare_multimodal_prefill",
        lambda *_a, **_kw: ([1, 2, 10], mx.zeros((1, 3, 16), dtype=mx.float32), 0.01, 1),
    )
    eng._generate_multimodal("describe", [object()], speculative=False, max_tokens=4)

    # Site 2: generate_multimodal_batch -> run_decode_rolling
    fake_vis = SimpleNamespace(
        cfg=SimpleNamespace(
            boi_token_id=50,
            image_token_id=51,
            eoi_token_id=52,
            default_output_length=2,
            patch_size=16,
            pooling_kernel_size=3,
        ),
        encode_images=lambda vinputs, batch_size=8: [mx.zeros((2, 16), dtype=mx.float32) for _ in vinputs],
    )
    monkeypatch.setattr(eng, "_ensure_vision_model", lambda: fake_vis)
    import fast_shared.gemma4_vision as g4_vis

    monkeypatch.setattr(g4_vis, "preprocess_gemma4_image", lambda *_a, **_kw: SimpleNamespace(num_soft_tokens=2))
    eng.generate_multimodal_batch(["doc a", "doc b"], [[object()], [object()]], max_tokens=4)

    # Site 3: run_rolling -> run_decode_rolling
    eng.run_rolling(sys_ids=[1, 2], suf_ids_list=[[10], [11]], max_tokens=4, B_slots=2)

    # Site 4: generate_batch._decode_wave -> run_decode_prompt_lookup (B=2, speculative=True)
    eng.generate_batch(["doc a", "doc b"], speculative=True, max_tokens=4, use_ane_ring=False)

    # Site 5: generate_batch._decode_wave -> run_decode_batch (hetero wave fallback or speculative wave batch)
    # Trigger _decode_wave -> run_decode_batch via monkeypatching should_use_speculative / use_ane path:
    monkeypatch.setattr(eng_mod, "select_execution_plan", lambda *a, **kw: (True, 2))
    monkeypatch.setattr(
        eng,
        "_get_ane_worker",
        lambda _s, _p: SimpleNamespace(run_wave_cpu_ane=lambda sufs: {"sufs": sufs}),
    )
    monkeypatch.setattr(
        eng_mod,
        "ingest_ane_finish_tail_and_last",
        lambda _m, _c, sufs, _ane, _lcp: (
            mx.zeros((len(sufs), 1, 64), dtype=mx.float32),
            mx.array([len(s) for s in sufs], dtype=mx.int32),
            0.0,
            0.0,
            0.0,
        ),
    )
    eng.generate_batch(["doc a", "doc b"], mode="hetero", speculative=False, max_tokens=4, use_ane_ring=False)
    monkeypatch.undo()
    monkeypatch.setattr(eng_mod, "run_decode_rolling", _fake_roll)

    # Site 6: generate_batch rolling path (B=16 unconstrained, grammar=None) -> run_decode_rolling
    eng.generate_batch([f"doc_{i}" for i in range(16)], batch_size=16, max_tokens=4, use_ane_ring=False)

    expected_order = ["batch", "rolling", "rolling", "prompt_lookup", "batch", "rolling"]
    assert [tag for tag, _ in seen] == expected_order
    for tag, dec_fn in seen:
        assert callable(dec_fn), f"Missing decode_fn at {tag} call site!"
        assert dec_fn((10, 11, 12, 13)) == "\\frac{1}{"


def test_b16_unconstrained_rolling_spares_latex_markdown_code_and_breaks_prose_loop_cpu() -> None:
    """At B=16 (`grammar=None`, `model.tokenizer` unset), `FastGemma4Engine` spares LaTeX/table/code 4-grams."""
    vocab_n, eos_id, alt_tok, tok_map, benign_seqs, prose_loop = _build_structural_vocab()
    tok = _MiniTokenizer(tok_map)

    # Build a 16-slot batch: 5 LaTeX, 5 Markdown table, 5 Python code, 1 pathological prose loop.
    doc_specs: list[tuple[str, list[int]]] = []
    for i in range(15):
        kind = ("latex", "markdown_table", "python_code")[i % 3]
        doc_specs.append((kind, list(benign_seqs[kind])))
    doc_specs.append(("prose_loop", list(prose_loop)))
    assert len(doc_specs) == 16

    def _row_lg(target_tok: int) -> np.ndarray:
        row = np.full((vocab_n,), -20.0, dtype=np.float32)
        row[target_tok] = 20.0
        row[alt_tok] = 17.0  # +3.0 margin < 8.0 loop-breaker penalty
        return row

    class _MultiSlotRollModel:
        window_size = 512
        kv_i8 = False
        kv_i8_mode = "explicit"
        vocab_size = vocab_n
        final_logit_softcap = None
        new_to_old = np.arange(vocab_n, dtype=np.int32)
        old_to_new = np.arange(vocab_n, dtype=np.int32)
        # Crucially NO `.tokenizer` attribute (reproduces fs-n0xa root cause!).

        def __init__(self, seqs: list[list[int]]) -> None:
            self._seqs = seqs
            self._slot_to_doc: dict[int, int] = {}
            self._slot_step: dict[int, int] = {}

        def prefill_prefix(self, sys_ids: Any) -> dict[str, Any]:
            return {"l_sys": len(sys_ids), "k_sys": [], "v_sys": []}

        def make_slot_cache(
            self,
            prefix_kv: dict[str, Any],
            batch_size: int,
            doc_cap_full: int = 128,
            swa_ring_cap: int = 512,
            kv_i8: bool | None = None,
        ) -> dict[str, Any]:
            return {
                "batch_size": batch_size,
                "l_sys": int(prefix_kv["l_sys"]),
                "k_sys": [],
                "v_sys": [],
                "swa_cap": swa_ring_cap,
                "full_cap": doc_cap_full,
                "kv_i8": bool(kv_i8),
                "layers": [],
            }

        def prefill_slots_lazy_lg(
            self,
            sub_sufs: list[list[int]],
            target_slots: list[int],
            cache: dict[str, Any],
            **_kw: Any,
        ) -> tuple[mx.array, mx.array, list[int]]:
            k = len(target_slots)
            x_vals = np.zeros((k, 1, 4), dtype=np.float32)
            ams = np.zeros((k,), dtype=np.int32)
            offs: list[int] = []
            for r, s in enumerate(target_slots):
                doc_id = int(sub_sufs[r][0]) - 100
                self._slot_to_doc[s] = doc_id
                nxt = self._seqs[doc_id][0]
                self._slot_step[s] = 1
                x_vals[r, 0, 0] = float(nxt)
                ams[r] = nxt
                offs.append(int(cache["l_sys"]) + len(sub_sufs[r]))
            return mx.array(x_vals), mx.array(ams), offs

        def forward_decode_step_slot(
            self,
            toks: mx.array,
            cache: dict[str, Any],
            off: mx.array,
            slots: mx.array,
            n_keep: int = 1,
            return_logits: bool = False,
        ) -> tuple[mx.array, mx.array]:
            _ = (toks, cache, off, return_logits)
            slot_list = [int(x) for x in np.asarray(slots).tolist()[:n_keep]]
            x_vals = np.zeros((n_keep, 1, 4), dtype=np.float32)
            ams = np.zeros((n_keep,), dtype=np.int32)
            for r, s in enumerate(slot_list):
                doc_id = self._slot_to_doc[s]
                st = self._slot_step[s]
                seq = self._seqs[doc_id]
                nxt = seq[st] if st < len(seq) else eos_id
                self._slot_step[s] = st + 1
                x_vals[r, 0, 0] = float(nxt)
                ams[r] = nxt
            return mx.array(x_vals), mx.array(ams)

        def _apply_lm_head(self, x_fb: mx.array, apply_softcap: bool = True) -> mx.array:
            _ = apply_softcap
            x_np = np.asarray(x_fb, dtype=np.float32)
            rows = [_row_lg(int(round(float(x_np[r, 0, 0])))) for r in range(x_np.shape[0])]
            return mx.array(np.stack(rows, axis=0)[:, None, :], dtype=mx.float32)

    seqs = [seq for _, seq in doc_specs]
    sufs = [[100 + i, 2] for i in range(16)]
    max_toks = max(len(s) for s in seqs) + 2

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        # 1. Confirm bug reproduction when decode_fn=None and model.tokenizer is unset:
        #    benign LaTeX / Markdown table / Python code slots get falsely deflected to `alt_tok`.
        m_bug = _MultiSlotRollModel(seqs)
        res_without_decode_fn = run_decode_rolling(
            m_bug,  # type: ignore[arg-type]
            frozenset({eos_id}),
            None,
            {"l_sys": 0, "k_sys": [], "v_sys": []},
            sufs,
            max_tokens=max_toks,
            b_slots=16,
            sort_by_length=False,
            decode_fn=None,
        )
        for i in range(15):
            assert alt_tok in res_without_decode_fn["gen_toks"][i], (
                f"Expected slot {i} ({doc_specs[i][0]}) to be falsely penalized when decode_fn=None"
            )

        # 2. Through FastGemma4Engine.run_rolling (B=16, grammar=None): decode_fn=self._loop_decode_fn()
        #    spares ALL 15 benign structural slots while still breaking the pathological prose loop!
        m_fixed = _MultiSlotRollModel(seqs)
        eng = _make_bare_engine(m_fixed, tok)
        res_fixed = eng.run_rolling(
            sys_ids=[1, 2],
            suf_ids_list=sufs,
            max_tokens=max_toks,
            B_slots=16,
            sort_by_length=False,
            gh=None,
        )
        for i in range(15):
            kind, expected_seq = doc_specs[i]
            assert res_fixed["gen_toks"][i] == expected_seq[:-1], (
                f"Slot {i} ({kind}) falsely penalized at B=16: got {res_fixed['gen_toks'][i]}"
            )
            assert alt_tok not in res_fixed["gen_toks"][i]
        # Slot 15 (pathological prose loop) MUST still be broken by the loop breaker.
        assert alt_tok in res_fixed["gen_toks"][15]

        # 3. Also verify FastGemma4Engine.generate_batch (B=16, json_schema=None) end-to-end.
        m_gen = _MultiSlotRollModel(seqs)
        eng_gen = _make_bare_engine(m_gen, tok)
        eng_gen.encode_prompts = lambda prompts, **_kw: [[1, 2, 100 + idx, 2] for idx in range(len(prompts))]  # type: ignore[method-assign]
        batch_res = eng_gen.generate_batch(
            [f"file_{i}" for i in range(16)],
            json_schema=None,
            batch_size=16,
            max_tokens=max_toks,
            use_ane_ring=False,
        )
        assert batch_res.stats["rolling"] is True
        assert len(batch_res.items) == 16
        for i in range(15):
            kind, expected_seq = doc_specs[i]
            assert batch_res.items[i].token_ids == expected_seq[:-1], (
                f"generate_batch B=16 slot {i} ({kind}) falsely penalized!"
            )
        assert alt_tok in batch_res.items[15].token_ids
    finally:
        mx.set_default_device(prev_dev)
