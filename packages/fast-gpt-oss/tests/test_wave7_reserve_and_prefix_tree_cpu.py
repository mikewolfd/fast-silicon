"""CPU regression tests for fast-gpt-oss auto_answer_reserve (`fs-7ykp`) & PrefixTree (`fs-4yuy`)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import threading

import mlx.core as mx
import numpy as np

from fast_gpt_oss.engine import (
    FastGptOssEngine,
    _resolve_auto_answer_reserve,
    resolve_reasoning_params,
)
from fast_gpt_oss.tokenizer import FastGptOssTokenizer
from fast_shared.prefix_tree import PrefixTree

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from test_fast_gpt_oss import (  # noqa: E402
    _build_synthetic_mxfp4_model_dir,
    _write_synthetic_o200k_tokenizer,
)


def test_fs_7ykp_resolver_boundaries() -> None:
    # Backward compatibility: no max_tokens -> exact legacy returns
    assert resolve_reasoning_params(
        has_schema=False, reasoning_effort=None, reasoning_budget=None, enable_thinking=False
    ) == ("low", 0)
    assert resolve_reasoning_params(
        has_schema=True, reasoning_effort=None, reasoning_budget=None, enable_thinking=False
    ) == ("skip", 0)
    assert resolve_reasoning_params(
        has_schema=True, reasoning_effort="medium", reasoning_budget=None, enable_thinking=True
    ) == ("medium", 80)
    assert resolve_reasoning_params(
        has_schema=True, reasoning_effort=None, reasoning_budget=48, enable_thinking=False
    ) == ("low", 48)

    # Boundary max_tokens (< 512 bypassed; >= 512 reserves min(128, max_tokens // 4))
    assert _resolve_auto_answer_reserve(
        has_schema=False, eff_effort="low", reasoning_budget=None, max_tokens=511
    ) is None
    assert resolve_reasoning_params(
        has_schema=False, reasoning_effort="low", reasoning_budget=None, enable_thinking=False, max_tokens=511
    ) == ("low", 0)

    assert _resolve_auto_answer_reserve(
        has_schema=False, eff_effort="low", reasoning_budget=None, max_tokens=512
    ) == (384, 128)
    assert resolve_reasoning_params(
        has_schema=False, reasoning_effort="low", reasoning_budget=None, enable_thinking=False, max_tokens=512
    ) == ("low", 384)
    assert _resolve_auto_answer_reserve(
        has_schema=False, eff_effort="medium", reasoning_budget=None, max_tokens=600
    ) == (472, 128)
    assert _resolve_auto_answer_reserve(
        has_schema=False, eff_effort="high", reasoning_budget=None, max_tokens=1024
    ) == (896, 128)

    # Bypass conditions: skip/none, schema, explicit budget, opt-out
    assert resolve_reasoning_params(
        has_schema=False, reasoning_effort="skip", reasoning_budget=None, enable_thinking=False, max_tokens=1024
    ) == ("skip", 0)
    assert resolve_reasoning_params(
        has_schema=False, reasoning_effort="none", reasoning_budget=None, enable_thinking=False, max_tokens=1024
    ) == ("none", 0)
    assert resolve_reasoning_params(
        has_schema=True, reasoning_effort="low", reasoning_budget=None, enable_thinking=False, max_tokens=1024
    ) == ("low", 48)
    assert resolve_reasoning_params(
        has_schema=False, reasoning_effort="low", reasoning_budget=0, enable_thinking=False, max_tokens=1024
    ) == ("low", 0)
    assert resolve_reasoning_params(
        has_schema=False, reasoning_effort="low", reasoning_budget=64, enable_thinking=False, max_tokens=1024
    ) == ("low", 64)
    assert resolve_reasoning_params(
        has_schema=False,
        reasoning_effort="low",
        reasoning_budget=None,
        enable_thinking=False,
        max_tokens=1024,
        auto_answer_reserve=False,
    ) == ("low", 0)


def test_fs_7ykp_mock_all_trajectories() -> None:
    """Verify natural-close parity, unused-budget return, truncated recovery, overlap stripping, and mixed waves."""
    with tempfile.TemporaryDirectory() as td:
        tok_path = _write_synthetic_o200k_tokenizer(Path(td))
        tok = FastGptOssTokenizer(tok_path)

    trans_ids = tok.encode("<|end|><|start|>assistant<|channel|>final<|message|>")
    ret_id = tok.return_token_id
    special_set = set(trans_ids) | set(tok.final_stop_token_ids) | {tok.call_token_id}

    # Build distinct printable non-special single-token IDs from the synthetic vocabulary
    ana_words = [
        tid
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        for tid in tok.encode(ch)
        if tid not in special_set
    ]
    ana_words = list(dict.fromkeys(ana_words))
    assert len(ana_words) >= 32
    # Deterministic non-periodic stream over ana_words (zero repeated 4-grams so default loop_abort stays clear)
    _ana_rng = np.random.default_rng(77)
    ana_stream = [ana_words[int(i)] for i in _ana_rng.integers(0, len(ana_words), size=1024)]
    fin_words = [tid for tid in tok.encode("OK_FINAL_ANSWER") if tid not in special_set]
    vocab_n = max(max(ana_words), max(fin_words), max(trans_ids), ret_id) + 32

    class _TrajectoryModel:
        def __init__(self) -> None:
            self.new_to_old = np.arange(vocab_n, dtype=np.int32)
            self.old_to_new = np.arange(vocab_n, dtype=np.int32)
            self.vocab_n = vocab_n
            self.full_vocab_size = vocab_n
            self._cold_lm_head = None
            self.injected_chunks: list[list[int]] = []

        def _tag(self, seq: list[int]) -> str:
            txt = tok.decode(seq, skip_special_tokens=True)
            for tag in ("TRUNC_OVERLAP", "TRUNC_LONG_P2", "TRUNC_MID", "NAT_LONG_FINAL", "NAT_SHORT"):
                if tag in txt:
                    return tag
            return "NAT_SHORT"

        @staticmethod
        def _find_subseq(seq: list[int], sub: list[int]) -> int:
            n, m = len(seq), len(sub)
            for i in range(n - m, -1, -1):
                if seq[i : i + m] == sub:
                    return i
            return -1

        def _next_tok(self, prompt_len: int, full_seq: list[int]) -> int:
            tag = self._tag(full_seq[:prompt_len])
            gen = full_seq[prompt_len:]
            tpos = self._find_subseq(gen, trans_ids)
            if tpos >= 0:
                after = gen[tpos + len(trans_ids) :]
                k = len(after)
                if tag == "NAT_SHORT":
                    return fin_words[k % len(fin_words)] if k < len(fin_words) else ret_id
                if tag == "NAT_LONG_FINAL":
                    return ana_stream[k] if k < 420 else ret_id
                if tag == "TRUNC_MID":
                    return fin_words[k % len(fin_words)] if k < len(fin_words) else ret_id
                if tag == "TRUNC_OVERLAP":
                    return fin_words[k % len(fin_words)] if k < len(fin_words) else ret_id
                if tag == "TRUNC_LONG_P2":
                    return ana_stream[k] if k < 200 else ret_id
            k = len(gen)
            if tag == "NAT_SHORT":
                if k < 6:
                    return ana_stream[k]
                return trans_ids[k - 6]
            if tag == "NAT_LONG_FINAL":
                if k < 10:
                    return ana_stream[k]
                return trans_ids[k - 10]
            if tag == "TRUNC_OVERLAP":
                # Emit 381 analysis tokens then trans_ids[:3] ending exactly at len=384
                if k < 381:
                    return ana_stream[k]
                if k < 384:
                    return trans_ids[k - 381]
                return ana_stream[k]
            return ana_stream[k]

        def _logits_for(self, tids: list[int]) -> mx.array:
            arr = np.full((len(tids), vocab_n), -10.0, dtype=np.float32)
            for r, tid in enumerate(tids):
                arr[r, tid] = 10.0
            return mx.array(arr)

        def compute_shared_prefix(self, prefix_ids: list[int]) -> dict:
            return {"L_sys": len(prefix_ids), "prefix_ids": list(prefix_ids), "layers": []}

        def make_b1_cache(self, max_full_len: int) -> list[dict]:
            return [{"seq": [], "prompt_len": None, "cap": max_full_len}]

        def clone_b1_cache_from_prefix(self, sp: dict, max_full_len: int) -> list[dict]:
            return [{"seq": list(sp.get("prefix_ids", [])), "prompt_len": None, "cap": max_full_len}]

        def forward_b1(self, tokens: mx.array, cache: list[dict], last_only: bool = True) -> mx.array:
            ids = [int(x) for x in tokens[0].tolist()]
            st = cache[0]
            if st["prompt_len"] is None:
                st["seq"].extend(ids)
                st["prompt_len"] = len(st["seq"])
            else:
                if len(ids) > 1:
                    self.injected_chunks.append(list(ids))
                st["seq"].extend(ids)
            assert len(st["seq"]) <= st["cap"], f"b1_cache overflow: {len(st['seq'])} > {st['cap']}"
            nt = self._next_tok(st["prompt_len"], st["seq"])
            return self._logits_for([nt])[None, :, :]

        def alloc_batch_cache(self, sp: dict, B: int, suf_max: int, max_dec: int) -> dict:
            return {
                "B": B,
                "L_sys": int(sp["L_sys"]),
                "prefix_ids": list(sp.get("prefix_ids", [])),
                "suf_max": suf_max,
                "cap_full": suf_max + max_dec,
                "dec_cnt": 0,
                "seqs": [[] for _ in range(B)],
                "prompt_lens": [0] * B,
                "layers": [],
            }

        def prefill_batch_suffixes(self, suf_lists: list[list[int]], bc: dict, chunk_docs: int = 8) -> mx.array:
            tids = []
            for i, s in enumerate(suf_lists):
                bc["seqs"][i] = list(bc["prefix_ids"]) + list(s)
                bc["prompt_lens"][i] = len(bc["seqs"][i])
                tids.append(self._next_tok(bc["prompt_lens"][i], bc["seqs"][i]))
            return self._logits_for(tids)

        def decode_step_batch(
            self, tokens_1d: mx.array, bc: dict, samp_indices=None, skip_lm_head=False
        ) -> mx.array:
            toks = [int(x) for x in tokens_1d.tolist()]
            for i, t in enumerate(toks):
                bc["seqs"][i].append(t)
                assert len(bc["seqs"][i]) - bc["L_sys"] <= bc["cap_full"], "bc overflow!"
            bc["dec_cnt"] += 1
            idxs = [int(x) for x in samp_indices.tolist()] if samp_indices is not None else list(range(bc["B"]))
            tids = [self._next_tok(bc["prompt_lens"][i], bc["seqs"][i]) for i in idxs]
            return self._logits_for(tids)

        def append_batch_suffixes(self, extra_lists: list[list[int]], bc: dict, **kwargs) -> mx.array:
            tids = []
            for i, ex in enumerate(extra_lists):
                if len(ex) > 1:
                    self.injected_chunks.append(list(ex))
                bc["seqs"][i].extend(ex)
                assert len(bc["seqs"][i]) - bc["L_sys"] <= bc["cap_full"], "bc overflow in append!"
                tids.append(self._next_tok(bc["prompt_lens"][i], bc["seqs"][i]))
            bc["dec_cnt"] = 0
            return self._logits_for(tids)

        def compact_batch_cache(self, bc: dict, keep_local: list[int]) -> None:
            bc["B"] = len(keep_local)
            bc["seqs"] = [bc["seqs"][i] for i in keep_local]
            bc["prompt_lens"] = [bc["prompt_lens"][i] for i in keep_local]

        def extract_b1_cache(self, bc: dict, local_idx: int, max_rem: int) -> list[dict]:
            seq = list(bc["seqs"][local_idx])
            return [{"seq": seq, "prompt_len": bc["prompt_lens"][local_idx], "cap": len(seq) + max_rem + 16}]

    def _make_eng(model: _TrajectoryModel) -> FastGptOssEngine:
        eng = FastGptOssEngine.__new__(FastGptOssEngine)
        eng.tokenizer = tok
        eng.model = model
        eng.default_mode = "auto"
        eng.default_reasoning_effort = "low"
        eng.min_prefix_cache_tokens = 8
        eng._max_prefix_cache = 4
        eng._max_grammar_cache = 8
        eng._prefix_cache = {}
        eng._grammar_cache = {}
        eng.prefix_tree = None
        eng._lock = threading.RLock()
        eng._final_channel_seq = tok.final_channel_seq
        eng._start_assistant_seq = tuple(tok.encode("<|start|>assistant"))
        eng._trans_ids = trans_ids
        eng._dummy_pad_id = int(tok.encode(" ")[0])
        eng._host_memory_bytes = 24 << 30
        return eng

    model = _TrajectoryModel()
    eng = _make_eng(model)

    # 1. Natural-close bit-exact parity (`auto_answer_reserve=True` vs `False`) including unused-budget return
    for tag in ("NAT_SHORT", "NAT_LONG_FINAL"):
        off_res = eng.generate(f"Prompt {tag}", max_tokens=512, reasoning_effort="low", auto_answer_reserve=False)
        model.injected_chunks.clear()
        on_res = eng.generate(f"Prompt {tag}", max_tokens=512, reasoning_effort="low", auto_answer_reserve=True)
        assert on_res.token_ids == off_res.token_ids
        assert on_res.text == off_res.text
        assert on_res.reasoning == off_res.reasoning
        assert on_res.completion_tokens == off_res.completion_tokens
        assert on_res.finish_reason == off_res.finish_reason == "stop"
        assert len(model.injected_chunks) == 0

    # 2. Truncated analysis recovery (B=1): off returns empty "", on recovers non-empty final answer
    off_trunc = eng.generate("Prompt TRUNC_MID", max_tokens=512, reasoning_effort="low", auto_answer_reserve=False)
    assert off_trunc.text == "" and off_trunc.finish_reason == "length"

    on_trunc = eng.generate("Prompt TRUNC_MID", max_tokens=512, reasoning_effort="low", auto_answer_reserve=True)
    assert on_trunc.text == "OK_FINAL_ANSWER"
    assert on_trunc.reasoning and len(on_trunc.reasoning) > 100
    assert on_trunc.completion_tokens <= 512
    assert on_trunc.finish_reason == "stop"
    for leak in ("<|channel|>", "<|message|>", "<|start|>", "<|end|>", "assistant"):
        assert leak not in on_trunc.text

    # 3. Mid-transition overlap at token 384 (no duplicate <|end|> or partial header leak)
    model.injected_chunks.clear()
    c_ov = eng.generate("Prompt TRUNC_OVERLAP", max_tokens=512, reasoning_effort="low", auto_answer_reserve=True)
    assert c_ov.text == "OK_FINAL_ANSWER"
    assert c_ov.reasoning is not None and "assistant" not in c_ov.reasoning
    assert model.injected_chunks[-1] == [trans_ids[2]] + trans_ids[3:]

    # 4. Truncated P2 hits total max_tokens -> finish_reason == "length" with non-empty final text
    c_lp2 = eng.generate("Prompt TRUNC_LONG_P2", max_tokens=512, reasoning_effort="low", auto_answer_reserve=True)
    assert c_lp2.text.strip() != ""
    assert c_lp2.completion_tokens == 512
    assert c_lp2.finish_reason == "length"

    # 5. Bypass check: max_tokens=511 matches auto_answer_reserve=False bit-exactly
    b_511 = eng.generate("Prompt TRUNC_MID", max_tokens=511, reasoning_effort="low", auto_answer_reserve=False)
    c_511 = eng.generate("Prompt TRUNC_MID", max_tokens=511, reasoning_effort="low", auto_answer_reserve=True)
    assert c_511.token_ids == b_511.token_ids and c_511.text == ""

    # 6. Mixed batched wave (2 natural + 2 truncated including overlap)
    wave_prompts = ["Prompt NAT_SHORT", "Prompt NAT_LONG_FINAL", "Prompt TRUNC_MID", "Prompt TRUNC_OVERLAP"]
    off_wave = eng.generate_batch(
        wave_prompts, max_tokens=512, reasoning_effort="low", mode="batched", batch_size=4, auto_answer_reserve=False
    )
    on_wave = eng.generate_batch(
        wave_prompts, max_tokens=512, reasoning_effort="low", mode="batched", batch_size=4, auto_answer_reserve=True
    )
    assert on_wave.stats["mode_used"] == "batched"
    assert on_wave.stats["auto_answer_reserve"] is True
    for i in (0, 1):
        assert on_wave.items[i].token_ids == off_wave.items[i].token_ids
        assert on_wave.items[i].text == off_wave.items[i].text
        assert on_wave.items[i].finish_reason == "stop"
    for i in (2, 3):
        assert off_wave.items[i].text == ""
        assert on_wave.items[i].text == "OK_FINAL_ANSWER"
        assert on_wave.items[i].completion_tokens <= 512
        assert on_wave.items[i].finish_reason == "stop"
    assert "assistant" not in (on_wave.items[3].reasoning or "")

    # 7. Batched wave b1_tail_mode handoff before step 384
    c_tail = eng.generate_batch(
        ["Prompt NAT_SHORT", "Prompt TRUNC_MID"],
        max_tokens=512,
        reasoning_effort="low",
        mode="batched",
        batch_size=2,
        auto_answer_reserve=True,
    )
    assert c_tail.items[0].text == off_wave.items[0].text
    assert c_tail.items[1].text == "OK_FINAL_ANSWER"
    assert c_tail.items[1].completion_tokens <= 512


def test_fs_4yuy_prefix_tree_synthetic_model_cpu() -> None:
    """Verify PrefixTree 2-hit cold-burst guard, warm parity, radix branching, batched reuse, and LRU eviction."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            mdir = _build_synthetic_mxfp4_model_dir(tmp / "mxfp4", tmp / "tok")
            eng = FastGptOssEngine(
                home=tmp / "home",
                model_dir=mdir,
                vocab_out=276,
                warmup=False,
                prefix_cache_mb="auto",
                prefix_chunk_tokens=16,
            )
            ref_eng = FastGptOssEngine(
                home=tmp / "home",
                model_dir=mdir,
                vocab_out=276,
                warmup=False,
                prefix_cache_mb=0,
            )
            try:
                assert eng.prefix_tree is not None
                assert eng.prefix_tree.admission_min_hits == 2
                assert ref_eng.prefix_tree is None

                def _make_prompt(prefix_tag: str, body_tag: str) -> str:
                    p = " ".join([f"{prefix_tag} alpha beta gamma delta" for _ in range(12)])
                    return f"{p} || {body_tag}"

                # 1. Cold-burst guard (8 unique prompts -> 0 B held, circuit breaker untouched)
                for i in range(8):
                    prompt = _make_prompt(f"uniq{i}", f"q{i}")
                    r_cand = eng.generate(prompt, max_tokens=12, reasoning_effort="skip", use_chat_template=False)
                    r_ref = ref_eng.generate(prompt, max_tokens=12, reasoning_effort="skip", use_chat_template=False)
                    assert r_cand.token_ids == r_ref.token_ids
                st_cold = eng.prefix_tree.stats()
                assert st_cold["bytes_held"] == 0
                assert st_cold["node_count"] == 0
                assert st_cold["circuit_breaker_open"] is False
                assert len(eng.prefix_tree._recent_outcomes) == 0

                # 2. 2nd-sighting admission + 3rd-sighting warm hit + bit-exact parity
                shared_sys = " ".join(["shared contract clause alpha beta gamma" for _ in range(12)])
                p1, p2, p3 = (
                    f"{shared_sys} || question one",
                    f"{shared_sys} || question two",
                    f"{shared_sys} || question three",
                )
                r1 = eng.generate(p1, max_tokens=16, reasoning_effort="skip", use_chat_template=False)
                assert eng.prefix_tree.bytes_held == 0
                r2 = eng.generate(p2, max_tokens=16, reasoning_effort="skip", use_chat_template=False)
                assert eng.prefix_tree.bytes_held > 0 and eng.prefix_tree.node_count >= 2
                hits_before = eng.prefix_tree.hits
                r3 = eng.generate(p3, max_tokens=16, reasoning_effort="skip", use_chat_template=False)
                assert eng.prefix_tree.hits == hits_before + 1
                for p_txt, r_c in ((p1, r1), (p2, r2), (p3, r3)):
                    r_ref = ref_eng.generate(p_txt, max_tokens=16, reasoning_effort="skip", use_chat_template=False)
                    assert r_c.token_ids == r_ref.token_ids

                # 3. Radix partial sub-prefix hit + branch extension
                half_sys = " ".join(["shared contract clause alpha beta gamma" for _ in range(6)])
                p_branch = f"{half_sys} || completely different branch tail delta epsilon zeta"
                hits_before = eng.prefix_tree.hits
                nodes_before = eng.prefix_tree.node_count
                r_br = eng.generate(p_branch, max_tokens=16, reasoning_effort="skip", use_chat_template=False)
                r_br_ref = ref_eng.generate(p_branch, max_tokens=16, reasoning_effort="skip", use_chat_template=False)
                assert eng.prefix_tree.hits == hits_before + 1
                assert eng.prefix_tree.node_count > nodes_before
                assert r_br.token_ids == r_br_ref.token_ids

                # 4. Batched waves (B=4): cross-mode reuse from B=1 + new shared wave prefix
                wave_shared = [f"{shared_sys} || batch doc {k}" for k in range(4)]
                hits_before = eng.prefix_tree.hits
                w_cand = eng.generate_batch(
                    wave_shared, max_tokens=16, reasoning_effort="skip", use_chat_template=False, mode="batched", batch_size=4
                )
                w_ref = ref_eng.generate_batch(
                    wave_shared, max_tokens=16, reasoning_effort="skip", use_chat_template=False, mode="batched", batch_size=4
                )
                assert eng.prefix_tree.hits == hits_before + 1
                for k in range(4):
                    assert w_cand.items[k].token_ids == w_ref.items[k].token_ids

                wave_new_sys = " ".join(["novel batch prefix omega psi chi" for _ in range(12)])
                w1_prompts = [f"{wave_new_sys} || w1 doc {k}" for k in range(4)]
                w2_prompts = [f"{wave_new_sys} || w2 doc {k}" for k in range(4)]
                w1_c = eng.generate_batch(
                    w1_prompts, max_tokens=14, reasoning_effort="skip", use_chat_template=False, mode="batched", batch_size=4
                )
                w1_r = ref_eng.generate_batch(
                    w1_prompts, max_tokens=14, reasoning_effort="skip", use_chat_template=False, mode="batched", batch_size=4
                )
                for k in range(4):
                    assert w1_c.items[k].token_ids == w1_r.items[k].token_ids
                hits_before = eng.prefix_tree.hits
                w2_c = eng.generate_batch(
                    w2_prompts, max_tokens=14, reasoning_effort="skip", use_chat_template=False, mode="batched", batch_size=4
                )
                w2_r = ref_eng.generate_batch(
                    w2_prompts, max_tokens=14, reasoning_effort="skip", use_chat_template=False, mode="batched", batch_size=4
                )
                assert eng.prefix_tree.hits == hits_before + 1
                for k in range(4):
                    assert w2_c.items[k].token_ids == w2_r.items[k].token_ids

                # 5. Strict byte-budgeted LRU eviction
                one_node_bytes = eng.prefix_tree.bytes_held // max(1, eng.prefix_tree.node_count)
                tight_budget = one_node_bytes * 4
                eng.prefix_tree = PrefixTree(chunk_tokens=16, byte_budget=tight_budget, admission_min_hits=1)
                for b_i in range(5):
                    p_ev = _make_prompt(f"evict{b_i}", f"body{b_i}")
                    eng.generate(p_ev, max_tokens=8, reasoning_effort="skip", use_chat_template=False)
                    assert eng.prefix_tree.bytes_held <= tight_budget
                assert eng.prefix_tree.evicted_nodes > 0
            finally:
                eng.close()
                ref_eng.close()
                assert eng.prefix_tree.bytes_held == 0
    finally:
        mx.set_default_device(prev_dev)
