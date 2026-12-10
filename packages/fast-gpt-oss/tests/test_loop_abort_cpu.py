"""Pure-CPU tests for fast-gpt-oss catastrophic token-loop early abort (`fs-88os`)."""

from __future__ import annotations

import threading
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_gpt_oss.engine import FastGptOssEngine


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


class _FakeHarmonyTokenizer:
    final_stop_token_ids = frozenset({999})
    return_token_id = 999
    eos_token_id = 999
    pad_token_id = 0

    def __init__(self, id_to_str: dict[int, str]) -> None:
        self._map = id_to_str

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(self._map.get(int(i), f"t{i}") for i in ids)

    def encode_chat_prompt(self, user_text: str, **_kw: Any) -> list[int]:
        return [1, 2, 3, len(user_text) % 20 + 10]


class _FakeLoopModel:
    """Deterministic fake model that emits either a catastrophic loop or a clean short answer."""

    def __init__(self, vocab_size: int = 1024, script_by_doc: dict[int, list[int]] | None = None) -> None:
        self.new_to_old = np.arange(vocab_size, dtype=np.int32)
        self.vocab_size = vocab_size
        self._script_by_doc = script_by_doc or {}
        self._step_by_doc: dict[int, int] = {}

    def _next_logits(self, doc_tag: int) -> np.ndarray:
        seq = self._script_by_doc.get(doc_tag, [999])
        idx = self._step_by_doc.get(doc_tag, 0)
        self._step_by_doc[doc_tag] = idx + 1
        tok = seq[min(idx, len(seq) - 1)]
        lg = np.full((self.vocab_size,), -10.0, dtype=np.float32)
        lg[tok] = 20.0
        return lg

    def make_b1_cache(self, max_len: int = 256) -> list[dict[str, Any]]:
        del max_len
        return [{"doc_tag": 0}]

    def compute_shared_prefix(self, prefix_ids: list[int]) -> dict[str, Any]:
        return {"L_sys": len(prefix_ids)}

    def alloc_batch_cache(self, sp: dict[str, Any], *, B: int, suf_max: int = 64, max_dec: int = 64) -> dict[str, Any]:
        del sp, suf_max, max_dec
        return {"B": B, "tags": [0] * B, "layers": []}

    def prefill_batch_suffixes(self, suf_lists: list[list[int]], bc: dict[str, Any], chunk_docs: int = 8) -> mx.array:
        del chunk_docs
        tags = [int(s[-1]) for s in suf_lists]
        bc["tags"] = tags
        bc["B"] = len(tags)
        rows = np.stack([self._next_logits(t) for t in tags], axis=0)
        return mx.array(rows, dtype=mx.float32)

    def forward_b1(self, toks: mx.array, cache: list[dict[str, Any]], last_only: bool = True) -> mx.array:
        del last_only
        t_np = np.asarray(toks, dtype=np.int32)
        if t_np.shape[-1] > 1:
            cache[0]["doc_tag"] = int(t_np[0, -1])
        lg = self._next_logits(cache[0]["doc_tag"])
        return mx.array(lg[None, None, :], dtype=mx.float32)

    def prefill_batch_with_prefix(
        self,
        prefix_ids: list[int],
        suf_lists: list[list[int]],
        *,
        max_new_tokens: int = 64,
        chunk_docs: int = 8,
        prefix_cache: Any = None,
    ) -> tuple[mx.array, dict[str, Any], float, bool]:
        del prefix_ids, max_new_tokens, chunk_docs, prefix_cache
        tags = [int(s[-1]) for s in suf_lists]
        rows = np.stack([self._next_logits(t) for t in tags], axis=0)
        return mx.array(rows, dtype=mx.float32), {"B": len(tags), "tags": tags, "layers": []}, 0.0, False

    def decode_step_batch(self, tok_mx: mx.array, bc: dict[str, Any], samp_indices: Any = None, skip_lm_head: bool = False) -> mx.array | None:
        del tok_mx
        if skip_lm_head:
            return None
        tags = bc["tags"]
        locs = list(range(len(tags))) if samp_indices is None else [int(x) for x in np.asarray(samp_indices).tolist()]
        rows = np.stack([self._next_logits(tags[loc]) for loc in locs], axis=0)
        return mx.array(rows, dtype=mx.float32)

    def compact_batch_cache(self, bc: dict[str, Any], keep_local: list[int]) -> None:
        bc["tags"] = [bc["tags"][i] for i in keep_local]
        bc["B"] = len(keep_local)

    def extract_b1_cache(self, bc: dict[str, Any], loc: int, max_rem: int = 64) -> list[dict[str, Any]]:
        del max_rem
        return [{"doc_tag": bc["tags"][loc]}]


def _make_stub_engine(script_by_doc: dict[int, list[int]], id_to_str: dict[int, str]) -> FastGptOssEngine:
    eng = FastGptOssEngine.__new__(FastGptOssEngine)
    eng.model = _FakeLoopModel(script_by_doc=script_by_doc)  # type: ignore[assignment]
    eng.tokenizer = _FakeHarmonyTokenizer(id_to_str)  # type: ignore[assignment]
    eng._lock = threading.Lock()
    eng._prefix_tree = None
    eng.min_prefix_cache_tokens = 99999
    eng._trans_ids = ()
    eng._dummy_pad_id = 0
    eng._cached_loop_decode_fn = None
    eng.default_mode = "gpu"
    eng.default_reasoning_effort = "low"
    eng.default_max_batch = 8
    eng._advance_channel_and_check_stop = lambda tok, _ids, in_fin: (in_fin, tok == 999)  # type: ignore[method-assign]
    return eng


def test_b1_catastrophic_loop_aborts_early_and_exempts_structured_tables() -> None:
    """Verify B=1 aborts catastrophic repeats in <= 48 tokens with 0 false positives on valid JSON/tables."""
    id_map = {
        100: " hallucinate",
        101: " loop",
        200: '{"v":',
        201: " 1,",
        202: " 2,",
        203: " 3}",
        300: " | ",
        301: "0.00",
    }
    # Doc tag 14 repeats [100, 101] forever (catastrophic period-2 prose loop)
    eng = _make_stub_engine({14: [100, 101] * 200}, id_map)
    res = eng._run_b1_single(
        [1, 2, 3, 14],
        shared_prefix=None,
        prefix_len=0,
        grammar=None,
        max_tokens=2048,
        temperature=0.0,
        top_p=1.0,
        rng=np.random.default_rng(0),
        started_in_final=True,
        analysis_budget=0,
        auto_answer_reserve_applied=False,
    )
    assert res["loop_aborted"] is True
    assert res["finished"] is False
    assert res["hit_length"] is False
    assert len(res["out_ids"]) <= 48

    # Structural/numeric exemptions: repetitive numeric table cells & valid JSON arrays do NOT false-abort
    num_table = [300, 301] * 16
    assert eng._is_catastrophic_loop(num_table) is False
    json_arr = [200, 201, 202, 203] * 4
    assert eng._is_catastrophic_loop(json_arr) is False


def test_batched_wave_evicts_looping_slot_while_healthy_sibling_finishes() -> None:
    """Verify B>1 wave evicts looping slot early without stalling healthy sibling."""
    id_map = {100: " spam", 101: " text", 50: " ok", 51: " done"}
    # Prompt 0 (tag 11): catastrophic loop; Prompt 1 (tag 12): finishes in 3 tokens + stop
    eng = _make_stub_engine(
        {
            11: [100, 101] * 200,
            12: [50, 51, 999],
        },
        id_map,
    )
    w_res = eng._run_batched_wave(
        [[1, 2, 3, 11], [1, 2, 3, 12]],
        grammar=None,
        per_doc_grammars=None,
        whitespace_flexible=None,
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        rng=np.random.default_rng(0),
        started_in_final=True,
        analysis_budget=0,
        chunk_docs=8,
        auto_answer_reserve_applied=False,
    )
    assert w_res["loop_aborted_slots"] == [True, False]
    assert w_res["finished"] == [False, True]
    assert len(w_res["out_ids"][0]) <= 48
    assert w_res["out_ids"][1] == [50, 51, 999]
