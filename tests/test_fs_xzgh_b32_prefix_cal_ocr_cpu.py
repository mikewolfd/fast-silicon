"""CPU unit tests covering all 5 acceptance criteria of `fs-xzgh`:
1. Opt-in prompt-first shared-prefix templates for Kev, RAGTruth, and OvisOCR (>=80% prefix hit on same-prompt/diff-file).
2. <=4-entry <256-tok header cache (<8 MiB) in PrefixTree + fast-gpt-oss engine wiring.
3. Batched flagged pages in fast_qwen4.vision.escalate_flagged_ocr_pages sharing QWEN4_OCR_PROMPT.
4. Shared-prefix dedup in GPTQ / Hutchinson / ActGRA / PRISM calibration + chunked certify_prop91_hellinger_chord logits.
5. >=32-doc heterogeneous real-file B=16..32 validation harness (per-file p95 KL, B=1 vs B=32 invariance, swap_delta <= 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
import pytest

from fast_decision_models.genrm import format_ragtruth_prompt, format_ragtruth_prompt_first
from fast_decision_models.kev_mlx import encode_kev_questions
from fast_gpt_oss.engine import FastGptOssEngine
from fast_ocr.ovis_engine import DEFAULT_OVIS_PROMPT, build_ovis_prompt_parts
from fast_qwen4.vision import (
    QWEN4_OCR_PROMPT,
    build_qwen4_multimodal_prompt,
    escalate_flagged_ocr_pages,
)
from fast_shared.gptq_mlx_packer import compute_gptq_cholesky_hinv
from fast_shared.mixed_bit_calibrator import (
    build_prefix_dedup_mask,
    build_hutchinson_cli_parser,
    calibrate_qwen3_hutchinson_kkt,
    certify_prop91_hellinger_chord,
    detect_shared_prefix_len,
)
from fast_shared.prefix_tree import (
    DEFAULT_MAX_HEADER_BYTES,
    DEFAULT_MAX_HEADER_ENTRIES,
    PrefixTree,
)
from fast_shared.subspace_adapter import CleanAnchorCovarianceCollector

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(42)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


class _WordTok:
    def __init__(self) -> None:
        self._v: dict[str, int] = {
            "<|fim_prefix|>": 1,
            "<|fim_middle|>": 2,
            "<|box_start|>": 3,
            "<|box_end|>": 4,
            "<|fim_suffix|>": 5,
            "<|im_start|>": 6,
            "<|im_end|>": 7,
        }

    def _ids(self, text: str) -> list[int]:
        out: list[int] = []
        for w in text.split():
            tid = self._v.get(w)
            if tid is None:
                tid = 100 + len(self._v)
                self._v[w] = tid
            out.append(tid)
        return out

    def encode(self, text: str, add_special_tokens: bool = False, allow_special: bool = False):
        ids = self._ids(text)
        if allow_special:
            return ids
        # Support both HF Tokenizer (.ids) and list return patterns
        class _Res(list):
            @property
            def ids(self):
                return list(self)

        return _Res(ids)

    def token_to_id(self, tok: str) -> int:
        return self._v[tok]


def test_prompt_first_shared_prefix_templates_hit_ge_80pct_and_preserve_legacy() -> None:
    import validate_b32_heterogeneous as vh

    fixture = vh.load_heterogeneous_fixture()
    hits = vh.evaluate_template_prefix_hits(fixture)

    # Legacy templates had ~0% shared prefix across different files
    assert hits["kev_legacy"]["prefix_hit_rate"] < 0.10
    assert hits["ragtruth_legacy"]["prefix_hit_rate"] < 0.15
    assert hits["ovis_legacy"]["prefix_hit_rate"] < 0.25

    # Opt-in prompt-first variants achieve >=80% (in fact 100%) shared prefix hit
    assert hits["kev_prompt_first"]["prefix_hit_rate"] >= 0.80
    assert hits["ragtruth_prompt_first"]["prefix_hit_rate"] >= 0.80
    assert hits["ovis_prompt_first"]["prefix_hit_rate"] >= 0.80

    # Backwards compatibility: default calls preserve legacy order verbatim
    legacy_rt = format_ragtruth_prompt(context="DOC", query="Q", response="R")
    assert legacy_rt.startswith("[Reference Context]\nDOC")
    pf_rt = format_ragtruth_prompt_first(context="DOC", query="Q", response="R")
    assert pf_rt.startswith("[Audit Instruction]\n") and "[Reference Context]\nDOC" in pf_rt

    pre_l, suf_l = build_ovis_prompt_parts(DEFAULT_OVIS_PROMPT, prompt_first=False)
    pre_p, suf_p = build_ovis_prompt_parts(DEFAULT_OVIS_PROMPT, prompt_first=True)
    assert DEFAULT_OVIS_PROMPT in suf_l and DEFAULT_OVIS_PROMPT not in pre_l
    assert DEFAULT_OVIS_PROMPT in pre_p and DEFAULT_OVIS_PROMPT not in suf_p

    # Kev pointer offsets remain strictly valid under prompt_first=True
    tok = _WordTok()
    qdefs = [{"type": "noul", "instructions": "Check if invoice is paid in full", "criteria": {"false": "unpaid", "true": "paid"}}]
    s_pf, rows_pf = encode_kev_questions(tok, "Invoice #123 PAID $50", qdefs, prompt_first=True)
    assert s_pf[0] == 2  # q_id hoisted first
    assert 1 in s_pf  # state_id follows hoisted prompt
    assert len(rows_pf) == 1
    assert rows_pf[0]["decide"] == len(rows_pf[0]["ids"]) - 1
    assert all(0 <= idx < rows_pf[0]["decide"] for idx in rows_pf[0]["opts"])

    # Qwen4 multimodal prompt_first hoists QWEN4_OCR_PROMPT before <|vision_start|>
    q4_pf = build_qwen4_multimodal_prompt(tok, 6, QWEN4_OCR_PROMPT, prompt_first=True)
    q4_leg = build_qwen4_multimodal_prompt(tok, 6, QWEN4_OCR_PROMPT, prompt_first=False)
    assert q4_pf.index(248053) > q4_leg.index(248053)


def test_prefix_tree_and_gpt_oss_sub256_header_cache_bounds() -> None:
    assert DEFAULT_MAX_HEADER_ENTRIES == 4
    assert DEFAULT_MAX_HEADER_BYTES == 8 * 1024 * 1024

    pt = PrefixTree(chunk_tokens=256, max_header_entries=4, max_header_bytes=8 * 1024 * 1024)
    # Tokens < 8 or >= 256 are ignored by header cache
    assert pt.put_header([1, 2, 3], {"a": np.zeros(4, dtype=np.float32)}) is False
    assert pt.put_header(list(range(256)), {"a": np.zeros(4, dtype=np.float32)}) is False

    # Oversized payload (>8 MiB) rejected
    big = np.zeros((3 * 1024 * 1024,), dtype=np.float32)  # 12 MiB
    assert pt.put_header(list(range(32)), big) is False
    assert pt.header_stats()["header_entries"] == 0

    # Insert 5 distinct <256-tok headers -> LRU caps cleanly at <=4 entries and <8 MiB
    for i in range(5):
        hdr = [1000 + i] + list(range(1, 40))
        payload = np.full((1024,), i, dtype=np.float32)
        assert pt.put_header(hdr, payload) is True
    hs = pt.header_stats()
    assert hs["header_entries"] == 4
    assert hs["header_evictions"] == 1
    assert hs["header_bytes_held"] < 8 * 1024 * 1024
    # Entry 0 evicted, entries 1..4 hit
    assert pt.match_header([1000] + list(range(1, 40))) is None
    hit1 = pt.match_header([1001] + list(range(1, 40)))
    assert hit1 is not None and float(hit1[0]) == 1.0

    # FastGptOssEngine._get_or_compute_prefix reuses <256-tok header on wave 2+ with zero recompute
    compute_calls = 0

    class _FakeModel:
        def compute_shared_prefix(self, ids: list[int]) -> dict[str, Any]:
            nonlocal compute_calls
            compute_calls += 1
            return {"l_sys": len(ids), "kv": np.zeros((16, 16), dtype=np.float32)}

    eng = object.__new__(FastGptOssEngine)
    eng.model = _FakeModel()
    eng.min_prefix_cache_tokens = 8
    eng.prefix_tree = PrefixTree(chunk_tokens=256)
    eng._can_use_prefix_tree = lambda: True  # type: ignore[method-assign]

    short_hdr = list(range(10, 90))  # 80 tokens (8 <= L < 256)
    sp1, _, hit_a = eng._get_or_compute_prefix(short_hdr)
    sp2, _, hit_b = eng._get_or_compute_prefix(short_hdr)
    assert hit_a is False and hit_b is True
    assert compute_calls == 1
    assert sp1["l_sys"] == 80 and sp2["l_sys"] == 80


def test_escalate_flagged_ocr_pages_batches_with_shared_prompt_and_releases_ovis() -> None:
    @dataclass
    class _FakeOvisRes:
        text: str
        raw_text: str
        backend_used: str = "ovis"
        finish_reason: str = "stop"
        confidence: dict[str, Any] = field(default_factory=dict)
        metadata: dict[str, Any] = field(default_factory=dict)

    events: list[str] = []
    batch_calls: list[dict[str, Any]] = []

    class _FakeQwen4Eng:
        model_name = "qwen4-test"
        last_mtp_stats = None

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            events.append("qwen4_init")

        def __enter__(self) -> "_FakeQwen4Eng":
            return self

        def __exit__(self, *_a: Any) -> None:
            events.append("qwen4_close")

        def ocr_images_batch(self, imgs: list[Image.Image], **kw: Any) -> list[Any]:
            events.append(f"ocr_images_batch:{len(imgs)}")
            batch_calls.append({"n": len(imgs), **kw})
            return [
                SimpleNamespace(text=f"CLEAN_PAGE_{i}", prompt_tokens=120, completion_tokens=20, finish_reason="stop")
                for i in range(len(imgs))
            ]

    ovis_res = [
        _FakeOvisRes("good", "good", metadata={"logprob_confidence": {"low_conf_frac": 0.01, "mean_margin": 12.0, "min_window_margin": 10.0}}),
        _FakeOvisRes("bad1", "bad1", metadata={"logprob_confidence": {"low_conf_frac": 0.25, "mean_margin": 4.0, "min_window_margin": 2.0}}),
        _FakeOvisRes("bad2", "bad2", metadata={"logprob_confidence": {"low_conf_frac": 0.30, "mean_margin": 3.5, "min_window_margin": 1.8}}),
    ]
    imgs = [Image.new("RGB", (64, 64), color=(255, 255, 255)) for _ in range(3)]
    merged, summary = escalate_flagged_ocr_pages(
        ovis_res,
        imgs,
        release_ovis_fn=lambda: events.append("release_ovis"),
        engine_factory=_FakeQwen4Eng,
        batch_size=4,
    )
    assert events[:3] == ["release_ovis", "qwen4_init", "ocr_images_batch:2"]
    assert summary["batched"] is True
    assert summary["escalated_indices"] == [1, 2]
    assert batch_calls[0]["prompt"] == QWEN4_OCR_PROMPT
    assert batch_calls[0]["prompt_first"] is True
    assert merged[0].text == "good"
    assert merged[1].text == "CLEAN_PAGE_0"
    assert merged[2].text == "CLEAN_PAGE_1"
    assert merged[1].metadata["qwen4_vlm_escalation"]["batched"] is True


def test_calibration_prefix_dedup_and_chunked_prop91_parity() -> None:
    # 1. Shared-prefix detection + mask
    pfx = list(range(100, 120))  # 20 shared tokens
    rows = [pfx + [200 + i, 300 + i, 400 + i, 500 + i] for i in range(16)]
    assert detect_shared_prefix_len(rows) == 20
    mask, p_len = build_prefix_dedup_mask(rows)
    assert p_len == 20
    assert mask.shape == (16, 24)
    assert bool(np.all(mask[0]))  # row 0 keeps prefix once
    assert not bool(np.any(mask[1:, :20]))  # rows 1..15 drop duplicate prefix
    assert bool(np.all(mask[1:, 20:]))  # rows 1..15 keep unique suffixes

    # 2. GPTQ Hessian dedup prevents rank bias on B=16 shared-prefix activations
    rng = np.random.default_rng(7)
    pfx_act = rng.standard_normal((1, 20, 16)).astype(np.float32) * 5.0
    suf_act = rng.standard_normal((16, 8, 16)).astype(np.float32)
    x_batched = np.concatenate([np.broadcast_to(pfx_act, (16, 20, 16)), suf_act], axis=1)
    u_dedup, _ = compute_gptq_cholesky_hinv(x_batched, shared_prefix_tokens=20, warn_underdetermined=False)
    # Manually deduplicated reference
    x_manual = np.concatenate([pfx_act[0], suf_act.reshape(-1, 16)], axis=0)
    u_ref, _ = compute_gptq_cholesky_hinv(x_manual, warn_underdetermined=False)
    np.testing.assert_allclose(u_dedup, u_ref, rtol=1e-5, atol=1e-5)

    # 3. CleanAnchorCovarianceCollector (ActGRA/PRISM/PROUD) shared_prefix_tokens dedup
    col_a = CleanAnchorCovarianceCollector(16)
    col_a.update(x_batched, shared_prefix_tokens=20)
    assert col_a.num_sequences == 16
    assert col_a.num_tokens == 28 + 15 * 8  # row 0: 28 toks, rows 1..15: 8 unique suffix toks

    # 4. Hutchinson KKT default --seq-len raised to 256 & chunked certify_prop91_hellinger_chord matches exact math
    parser = build_hutchinson_cli_parser()
    assert parser.parse_args(["--model-dir", "dummy"]).seq_len == 256

    class _ToyMLP(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _ToyLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(d)
            self.post_attention_layernorm = nn.RMSNorm(d)
            self.mlp = _ToyMLP(d)

        def self_attn(self, x: mx.array, _cache: Any = None) -> mx.array:
            return x * 0.0

    class _ToyModel(nn.Module):
        def __init__(self, v: int = 32, d: int = 16) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(v, d)
            self.layers = [_ToyLayer(d)]
            self.norm = nn.RMSNorm(d)
            self.lm_head = nn.Linear(d, v, bias=False)
            self.project_max_rows = 0

        def forward_hidden(self, ids: mx.array, _cache: Any = None) -> mx.array:
            h = self.embed_tokens(ids)
            for l in self.layers:
                h = h + l.mlp(l.post_attention_layernorm(h))
            return self.norm(h)

        def project_logits(self, h: mx.array) -> mx.array:
            self.project_max_rows = max(self.project_max_rows, int(h.shape[0]))
            return self.lm_head(h)

    toy = _ToyModel(v=32, d=16)
    mx.eval(toy.parameters())
    ids_b = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16]], dtype=mx.int32)
    cal_out = calibrate_qwen3_hutchinson_kkt(
        toy, [ids_b], use_fork_mask=False, k_probes=1, group_size=8, check_grad_parity=False, deduplicate_shared_prefix=True
    )
    assert cal_out["deduplicated_shared_prefix_tokens"] == 8
    # Row 0 contributes 12 tokens, row 1 contributes 4 unique suffix tokens -> mean = 8.0 tokens/seq
    assert cal_out["mean_masked_tokens_per_seq"] == 8.0

    # Chunked certify_prop91_hellinger_chord never projects more than `chunk_tokens` rows at once
    toy.project_max_rows = 0
    rows_c4 = certify_prop91_hellinger_chord(toy, ids_b, bits_list=(4,), group_size=8, chunk_tokens=4)
    assert toy.project_max_rows == 4
    toy.project_max_rows = 0
    rows_c24 = certify_prop91_hellinger_chord(toy, ids_b, bits_list=(4,), group_size=8, chunk_tokens=24)
    assert toy.project_max_rows == 24
    assert abs(rows_c4[0]["kl_exact"] - rows_c24[0]["kl_exact"]) < 1e-6
    assert abs(rows_c4[0]["h2_exact"] - rows_c24[0]["h2_exact"]) < 1e-6


def test_b32_heterogeneous_validation_harness_mock_cpu() -> None:
    import validate_b32_heterogeneous as vh

    receipt = vh.run_validation(batch_sizes=(16, 32), mock_cpu=True)
    assert receipt["passed"] is True
    assert receipt["n_docs"] >= 32
    assert receipt["length_ratio"] >= 5.0
    assert receipt["swap_delta_mib"] == 0.0
    assert receipt["all_prompt_first_ge_80pct"] is True
    for k in ("B=16", "B=32"):
        assert receipt["batch_invariance"][k]["p95_kl"] < 1e-6
        assert receipt["batch_invariance"][k]["greedy_invariance"] == 1.0


def test_caller_wiring_prompt_first_clis_cal_dedup_and_replay_ssm_auto_gating() -> None:
    """Verify end-to-end caller seams for --prompt-first CLIs, Gemma4 cal dedup, and ReplaySSM auto-gating."""
    import mlx.core as mx
    from fast_decision_models import cli as dm_cli
    from fast_decision_models.genrm import GenRMScorer
    from fast_gemma4.packager import quantize_affine_bits_u32
    from fast_gemma4.playbook_compiler import compute_module_nullspace_projector
    from fast_ocr import cli as ocr_cli
    from fast_qwen3.model import DeltaSlotCache, compact_hybrid_cache
    from fast_qwen3.multimodal_batch import _make_hybrid_cache
    from fast_shared.gdn_kernels import ReplaySsmRingBuffer

    # 1. fast-ocr CLI --prompt-first propagates into FastOCR / AutoOCRPipeline
    ocr_parser = ocr_cli.build_parser()
    ns_run = ocr_parser.parse_args(["run", "doc.png", "--prompt-first"])
    assert ns_run.prompt_first is True
    ocr_pipe = ocr_cli._build_ocr_from_args(ns_run)
    assert ocr_pipe.prompt_first is True
    ns_def = ocr_parser.parse_args(["run", "doc.png"])
    assert ns_def.prompt_first is False
    assert ocr_parser.parse_args(["parquet", "in.parquet", "out.parquet", "--prompt-first"]).prompt_first is True

    # 2. fast-decision-models CLI --prompt-first parses on score & bench; GenRM forwards prompt_order
    dm_parser = dm_cli.build_parser()
    assert dm_parser.parse_args(["score", "--question", "q", "--state", "s", "--prompt-first"]).prompt_first is True
    assert dm_parser.parse_args(["score", "--question", "q", "--state", "s"]).prompt_first is False
    assert dm_parser.parse_args(["bench", "--prompt-first"]).prompt_first is True

    seen_prompts: list[str] = []

    class _DummyGenRM(GenRMScorer):
        def __init__(self) -> None:
            pass

        def score_yes_no_logprob(self, prompts, **kwargs):
            seen_prompts.extend(prompts)
            return [0.9 for _ in prompts]

    g_dummy = _DummyGenRM()
    items = [
        {"context": "File A body", "query": "Is this grounded?", "response": "Yes A"},
        {"context": "File B body", "query": "Is this grounded?", "response": "Yes B"},
    ]
    g_dummy.score_ragtruth_faithfulness(items, prompt_order="prompt_first")
    assert len(seen_prompts) == 2
    assert seen_prompts[0].index("[User Query]\n") < seen_prompts[0].index("[Reference Context]\n")
    assert seen_prompts[1].index("[User Query]\n") < seen_prompts[1].index("[Reference Context]\n")

    # 3. Gemma-4 compute_module_nullspace_projector & quantize_affine_bits_u32 forward shared_prefix_tokens
    rng = np.random.default_rng(77)
    pfx = rng.standard_normal((1, 4, 32)).astype(np.float32) * 10.0
    sfx = rng.standard_normal((8, 6, 32)).astype(np.float32)
    acts = np.concatenate([np.broadcast_to(pfx, (8, 4, 32)), sfx], axis=1)
    spec_nod = compute_module_nullspace_projector(acts, shared_prefix_tokens=0)
    spec_ded = compute_module_nullspace_projector(acts, shared_prefix_tokens=4)
    assert spec_nod.num_tokens == 8 * 10
    assert spec_ded.num_tokens == 10 + 7 * 6
    w = rng.standard_normal((16, 32)).astype(np.float32)
    qw, qs, qb = quantize_affine_bits_u32(w, bits=4, group_size=32, x_cal_f32=acts, shared_prefix_tokens=4, warn_underdetermined=False)
    assert qw.shape == (16, 4) and qs.shape == (16, 1) and qb.shape == (16, 1)

    # 4. fast-qwen3 _make_hybrid_cache + compact_hybrid_cache preserve ReplaySSM ring & ragged slot_lengths
    class _ToyLM:
        def make_cache(self, *, kv_step=256, kv_i8=False, batch_size=1, verify_strategy="exact_replay", replay_window=None):
            return [DeltaSlotCache(state_mode="fp32", verify_strategy=verify_strategy, replay_window=replay_window or 16)]

    c16 = _make_hybrid_cache(_ToyLM(), kv_step=64, kv_i8=False, batch_size=16, verify_strategy="tree_wy_replay", replay_window=8)
    assert isinstance(c16[0], DeltaSlotCache)
    assert c16[0].verify_strategy == "tree_wy_replay"
    assert c16[0].replay_window == 8
    assert isinstance(c16[0]._replay_ring, ReplaySsmRingBuffer)

    ring = c16[0]._replay_ring
    k_b = mx.zeros((4, 3, 2, 16), dtype=mx.bfloat16)
    vt_b = mx.zeros((4, 3, 4, 16), dtype=mx.float32)
    g_b = mx.ones((4, 3, 4), dtype=mx.float32)
    c16[0].conv_state = mx.zeros((4, 3, 32), dtype=mx.bfloat16)
    c16[0]._rec_state = mx.zeros((4, 4, 16, 16), dtype=mx.float32)
    ring.append_ragged(k_b, vt_b, valid_lengths=[1, 3, 2, 0], g=g_b)
    compact_hybrid_cache(c16, [1, 3])
    assert ring.slot_lengths == (3, 0)
    assert int(c16[0]._rec_state.shape[0]) == 2
