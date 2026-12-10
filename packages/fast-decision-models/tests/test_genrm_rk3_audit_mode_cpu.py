"""Pure-CPU unit tests for fs-qybv (opt-in GenRMScorer audit_mode='rk3_deep_faithfulness')."""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace
from typing import Any
import warnings

import mlx.core as mx
import numpy as np
import pytest

from fast_decision_models.calibration import CalibrationProfile
from fast_decision_models.genrm import (
    AUDIT_MODE_RK3_DEEP_FAITHFULNESS,
    BEST_OF_K_GENRM_SYSTEM,
    RAGTRUTH_GENRM_RK3_PLATT_A,
    RAGTRUTH_GENRM_RK3_PLATT_B,
    RAGTRUTH_GENRM_RK3_PROFILE,
    RAGTRUTH_GENRM_SYSTEM,
    RERANK_CHOICE_GENRM_SYSTEM,
    RK3_DEEP_FAITHFULNESS_CONFIG,
    GenRMScorer,
    _apply_rk3_platt_binary_probs,
    _binary_fingerprint,
    load_ragtruth_profile,
    load_ragtruth_rk3_profile,
    score_next_token_logprobs_mlx,
)
from fast_qwen3.model import DeltaSlotCache, GrowingKVCache
from fast_shared import hw_check
from fast_shared.prefix_tree import PrefixTree


@pytest.fixture(autouse=True)
def _force_mlx_cpu() -> Any:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev_dev)


class _RK3SpyModel:
    """Minimal CPU model exposing both cached forward_hidden and forward_hidden_stateless_rk3."""

    def __init__(self, *, vocab_size: int = 128, hidden_size: int = 16) -> None:
        self.vocab_remap = None
        self.has_full_vocab_fallback = False
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.rk3_calls: list[dict[str, Any]] = []
        self.normal_calls: int = 0
        self._mpp_stats = {"enabled": True, "w4_calls": 0, "w8_calls": 0, "budget_skips": 0}
        # Weight rows for Yes (10, 11, 12, 13) vs No (20, 21, 22, 23)
        w = np.zeros((vocab_size, hidden_size), dtype=np.float32)
        for tid in (10, 11, 12, 13):
            w[tid, 0] = 1.0
        for tid in (20, 21, 22, 23):
            w[tid, 1] = 1.0
        self.lm_w = mx.array(w, dtype=mx.float32)

    def mpp_linear_stats(self) -> dict[str, Any]:
        return dict(self._mpp_stats)

    def make_cache(
        self,
        *,
        kv_step: int = 256,
        kv_i8: bool | str = False,
        gdn_state_mode: str = "fp32",
        batch_size: int = 1,
    ) -> list[Any]:
        _ = batch_size
        return [DeltaSlotCache(state_mode=gdn_state_mode), GrowingKVCache(step=kv_step, kv_i8=kv_i8)]

    def forward_hidden(self, input_ids: mx.array, cache: Any, **_kw: Any) -> mx.array:
        _ = cache
        self.normal_calls += 1
        self._mpp_stats["w4_calls"] += 1
        b_sz, s_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        arr = np.zeros((b_sz, s_len, self.hidden_size), dtype=np.float32)
        arr[:, :, 0] = 1.0
        return mx.array(arr, dtype=mx.float32)

    def forward_hidden_stateless_rk3(
        self,
        input_ids: mx.array,
        *,
        start_layer: int = 12,
        end_layer: int = 15,
        k_steps: int = 3,
        beta: float = 0.0,
        keep_from_col: int = 0,
        exact_order: bool = False,
    ) -> mx.array:
        self.rk3_calls.append(
            {
                "shape": tuple(int(d) for d in input_ids.shape),
                "start_layer": start_layer,
                "end_layer": end_layer,
                "k_steps": k_steps,
                "beta": beta,
                "keep_from_col": keep_from_col,
                "exact_order": exact_order,
            }
        )
        self._mpp_stats["w4_calls"] += 1
        b_sz, s_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        out_len = s_len - int(keep_from_col)
        # Simulate the audited -1.0 raw log-odds shift of RK3 on raw logits:
        # Yes logit = -1.0 + shift, No logit = 0.0
        tok_sum = int(np.asarray(input_ids).sum())
        shift = -1.0 + 0.1 * (tok_sum % 5)
        arr = np.zeros((b_sz, out_len, self.hidden_size), dtype=np.float32)
        arr[:, :, 0] = shift
        return mx.array(arr, dtype=mx.float32)

    def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
        _ = full_vocab
        return mx.matmul(h.astype(mx.float32), self.lm_w.T)


class _SimpleTok:
    def __init__(self) -> None:
        self.eos_token_id = 0
        self._fixed = {
            "Yes": [10],
            " Yes": [11],
            "yes": [12],
            " yes": [13],
            "No": [20],
            " No": [21],
            "no": [22],
            " no": [23],
            "A": [30],
            " A": [31],
            "B": [40],
            " B": [41],
            "C": [50],
            " C": [51],
            "D": [60],
            " D": [61],
            "True": [70],
            " True": [71],
            "true": [72],
            " true": [73],
            "False": [80],
            " False": [81],
            "false": [82],
            " false": [83],
            "Faithful (Yes or No):": [90, 91],
            "Answer:": [92],
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text in self._fixed:
            return list(self._fixed[text])
        return [100 + (sum(ord(c) for c in w) % 20) for w in str(text).split()]

    def encode_chat(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        enable_thinking: bool = False,
    ) -> list[int]:
        _ = system_prompt, enable_thinking
        return [1] + self.encode(prompt) + [2]


def _make_rk3_spy_engine() -> Any:
    return SimpleNamespace(
        _lock=threading.Lock(),
        tokenizer=_SimpleTok(),
        model=_RK3SpyModel(),
        _resolve_kv_i8=lambda _b, _l: False,
    )


def test_fs_qybv_default_none_parity_and_validation_cpu() -> None:
    """Default audit_mode=None is untouched, never invokes RK3, and rejects invalid audit configs."""
    eng_stock = _make_rk3_spy_engine()
    eng_explicit = _make_rk3_spy_engine()
    items = [
        {"context": "Revenue was $10M.", "query": "Verify", "response": "Revenue was $10M."},
        {"context": "Revenue was $10M.", "query": "Verify", "response": "Revenue was $99M."},
    ]

    with GenRMScorer(engine=eng_stock, batch_size=2) as s_def:
        assert s_def.audit_mode is None
        p_def = s_def.score_ragtruth_faithfulness(items)
    with GenRMScorer(engine=eng_explicit, batch_size=2, audit_mode=None) as s_none:
        assert s_none.audit_mode is None
        p_none = s_none.score_ragtruth_faithfulness(items)

    assert p_def == p_none
    assert eng_stock.model.rk3_calls == []
    assert eng_explicit.model.rk3_calls == []
    assert eng_stock.model.normal_calls == 1

    with pytest.raises(ValueError, match="Unsupported audit_mode"):
        GenRMScorer(engine=eng_stock, audit_mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="require audit_mode='rk3_deep_faithfulness'"):
        GenRMScorer(engine=eng_stock, rk3_platt_a=1.2)
    with pytest.raises(ValueError, match="require audit_mode='rk3_deep_faithfulness'"):
        GenRMScorer(engine=eng_stock, rk3_platt_b=0.5)
    with pytest.raises(ValueError, match="rk3_platt_a"):
        GenRMScorer(engine=eng_stock, audit_mode="rk3_deep_faithfulness", rk3_platt_a=0.0)
    with pytest.raises(ValueError, match="rk3_platt_b"):
        GenRMScorer(engine=eng_stock, audit_mode="rk3_deep_faithfulness", rk3_platt_b=float("nan"))

    # P2-8: _apply_rk3_platt_binary_probs rejects NaN/Inf cleanly instead of clamping to 1e-12.
    for bad_p in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Non-finite"):
            _apply_rk3_platt_binary_probs([bad_p, 0.5], 1.2, 2.2)


def test_fs_qybv_rewardbench2_rerank_and_public_k_guards_cpu() -> None:
    """audit_mode='rk3_deep_faithfulness' blocks RewardBench-2, rerank, K!=2 on both scorer and public MLX API."""
    eng = _make_rk3_spy_engine()

    # P1-5: Public score_next_token_logprobs_mlx enforces K == 2 for rk3_deep_faithfulness.
    with pytest.raises(ValueError, match="binary \\(2-option\\)"):
        score_next_token_logprobs_mlx(
            eng, [[1, 2, 3]], [[10], [20], [30]], audit_mode=AUDIT_MODE_RK3_DEEP_FAITHFULNESS
        )
    with pytest.raises(ValueError, match="binary \\(2-option\\)"):
        score_next_token_logprobs_mlx(
            eng, [], [[10], [20], [30], [40]], audit_mode=AUDIT_MODE_RK3_DEEP_FAITHFULNESS
        )
    with pytest.raises(ValueError, match="binary \\(2-option\\)"):
        score_next_token_logprobs_mlx(
            eng, [[1, 2]], [[10]], audit_mode=AUDIT_MODE_RK3_DEEP_FAITHFULNESS
        )

    with GenRMScorer(engine=eng, audit_mode=AUDIT_MODE_RK3_DEEP_FAITHFULNESS) as scorer:
        with pytest.raises(ValueError, match="RewardBench-2"):
            scorer.score_best_of_k([("Solve 2+2", ["4", "5", "6", "7"])])

        with pytest.raises(ValueError, match="RewardBench-2"):
            scorer.score_pairwise_swap_invariant([("Solve 2+2", "4", "5")])

        with pytest.raises(ValueError, match="choice reranking"):
            scorer.rerank_passages_choice(["q1"], [["doc a", "doc b"]])

        # P2-8: RERANK_CHOICE_GENRM_SYSTEM is explicitly blocked even via low-level score_choice_logprob.
        with pytest.raises(ValueError, match="choice reranking"):
            scorer.score_choice_logprob(
                ["rerank"], ("A", "B"), system_prompt=RERANK_CHOICE_GENRM_SYSTEM, verdict_suffix="Answer:"
            )

        with pytest.raises(ValueError, match="binary \\(2-option\\)"):
            scorer.score_choice_logprob(["pick best"], ("A", "B", "C", "D"))

        with pytest.raises(ValueError, match="RewardBench-2"):
            scorer.score_choice_logprob(
                ["compare"], ("A", "B"), system_prompt=BEST_OF_K_GENRM_SYSTEM, verdict_suffix="Answer:"
            )

        with pytest.raises(ValueError, match="RewardBench-2"):
            scorer.score_choice_logprob(
                ["compare"], ("Yes", "No"), system_prompt="RewardBench-2 judge", verdict_suffix="Answer:"
            )

        with pytest.raises(ValueError, match="RewardBench-2"):
            scorer.score_choice_logprob(
                ["compare"], ("A", "B"), system_prompt=None, verdict_suffix="Better response (A or B):"
            )

        rb2_prof = CalibrationProfile("toy", "rewardbench_2", "platt", threshold=0.0)
        with pytest.raises(ValueError, match="RewardBench-2"):
            scorer.decide_yes_no_logprob(["prompt"], profile=rb2_prof)

        # Unvalidated non-RAGTruth binary prompt / non-Yes/No labels emit UserWarning pointing to caller file!
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = scorer.score_choice_logprob(
                ["custom binary check"], ("True", "False"), system_prompt=RAGTRUTH_GENRM_SYSTEM, verdict_suffix="Answer:"
            )
            assert len(out) == 1
        assert len(caught) == 1
        assert "validated only for RAGTruth" in str(caught[0].message)
        assert caught[0].filename == __file__
        assert eng.model.normal_calls == 0


def test_fs_qybv_reversed_no_yes_label_order_no_sign_inversion_cpu() -> None:
    """P1-1 regression: ('No', 'Yes') calibrates the 'Yes' slot identically without Platt sign inversion."""
    # 1. MLX engine path
    eng = _make_rk3_spy_engine()
    prompts = ["Fact alpha beta", "Fact gamma delta epsilon"]
    with GenRMScorer(engine=eng, audit_mode=AUDIT_MODE_RK3_DEEP_FAITHFULNESS) as sc:
        yn = sc.score_choice_logprob(
            prompts, ("Yes", "No"), system_prompt=RAGTRUTH_GENRM_SYSTEM, verdict_suffix="Faithful (Yes or No):"
        )
        ny = sc.score_choice_logprob(
            prompts, ("No", "Yes"), system_prompt=RAGTRUTH_GENRM_SYSTEM, verdict_suffix="Faithful (Yes or No):"
        )
    for row_yn, row_ny in zip(yn, ny, strict=True):
        # row_yn = [p_yes_cal, p_no_cal]; row_ny MUST be [p_no_cal, p_yes_cal]!
        assert row_ny[1] == pytest.approx(row_yn[0], abs=1e-12)
        assert row_ny[0] == pytest.approx(row_yn[1], abs=1e-12)

    # 2. Pluggable logit_scorer path
    def _fake_scorer(ps: Any, _sys: Any, _suf: Any, variants: Any) -> list[list[float]]:
        first_is_no = str(variants[0][0]).strip().lower() == "no"
        # Raw Yes probability = 0.25 (negative log-odds -> Platt b=+2.25 lifts P(Yes) > 0.5)
        return [[0.75, 0.25] if first_is_no else [0.25, 0.75] for _ in ps]

    with GenRMScorer(logit_scorer=_fake_scorer, audit_mode=AUDIT_MODE_RK3_DEEP_FAITHFULNESS) as sc_fn:
        yn_fn = sc_fn.score_choice_logprob(
            ["p1"], ("Yes", "No"), system_prompt=RAGTRUTH_GENRM_SYSTEM, verdict_suffix="Faithful (Yes or No):"
        )
        ny_fn = sc_fn.score_choice_logprob(
            ["p1"], ("No", "Yes"), system_prompt=RAGTRUTH_GENRM_SYSTEM, verdict_suffix="Faithful (Yes or No):"
        )
    assert yn_fn[0][0] > 0.5  # Platt recentering lifts raw 0.25 -> ~0.71
    assert ny_fn[0][1] == pytest.approx(yn_fn[0][0], abs=1e-12)
    assert ny_fn[0][0] == pytest.approx(yn_fn[0][1], abs=1e-12)


def test_fs_qybv_rk3_plumbing_no_double_platt_and_bidirectional_fingerprint_isolation_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Verify RK3 hook plumbing, P1-2 custom Platt fail-closed, P1-3 no double-Platt, P1-4 provenance, reverse isolation."""
    monkeypatch.setattr(
        hw_check,
        "probe_host_hardware",
        lambda: {
            "chip_family": "M5",
            "mlx_version": "0.32.5",
            "macos_build": "26B131",
            "mlx_enable_tf32": True,
            "mlx_metal_no_nax": False,
        },
    )
    _binary_fingerprint.cache_clear()
    snap = (
        tmp_path
        / "models--mlx-community--Qwen3.5-4B-OptiQ-4bit"
        / "snapshots"
        / "4d4b423e71999777417dd587f429c9ad06e15dc0"
    )
    snap.mkdir(parents=True)

    eng = _make_rk3_spy_engine()
    eng.model_dir = snap
    items = [
        {"context": "Fact alpha beta", "query": "Check", "response": "Fact alpha"},
        {"context": "Fact gamma delta epsilon", "query": "Check", "response": "Wrong claim zeta"},
    ]

    # 1. Raw RK3 (a=1.0, b=0.0) exercises L12..L15 K=3 beta=0.0 hook
    with GenRMScorer(
        engine=eng,
        audit_mode="rk3_deep_faithfulness",
        rk3_platt_a=1.0,
        rk3_platt_b=0.0,
    ) as sc_raw:
        p_raw = sc_raw.score_ragtruth_faithfulness(items)

    assert len(eng.model.rk3_calls) == 2
    for call in eng.model.rk3_calls:
        assert call["start_layer"] == RK3_DEEP_FAITHFULNESS_CONFIG["start_layer"] == 12
        assert call["end_layer"] == RK3_DEEP_FAITHFULNESS_CONFIG["end_layer"] == 15
        assert call["k_steps"] == RK3_DEEP_FAITHFULNESS_CONFIG["k_steps"] == 3
        assert call["beta"] == RK3_DEEP_FAITHFULNESS_CONFIG["beta"] == 0.0
        assert call["exact_order"] is False
        assert call["keep_from_col"] == call["shape"][1] - 1

    # 2. P1-3 & P1-4: Verify RK3 profile identity Platt (no double-scaling!) and clean provenance.
    rk3_prof = load_ragtruth_rk3_profile()
    assert rk3_prof.platt_a == 1.0
    assert rk3_prof.platt_b == 0.0
    assert rk3_prof.threshold == 0.0
    assert rk3_prof.behaviour_digest is None
    assert rk3_prof.verified_on == ({"mlx_version": "0.32.5", "chip_family": "M5", "macos_build": "26B131"},)
    assert rk3_prof.fingerprint is not None
    assert rk3_prof.fingerprint["audit_mode"] == "rk3_deep_faithfulness"
    assert rk3_prof.fingerprint["rk3_platt_a"] == RAGTRUTH_GENRM_RK3_PLATT_A
    assert rk3_prof.fingerprint["rk3_platt_b"] == RAGTRUTH_GENRM_RK3_PLATT_B
    assert rk3_prof.fit_record is not None
    assert rk3_prof.fit_record["rk3_platt_a"] == RAGTRUTH_GENRM_RK3_PLATT_A
    assert rk3_prof.fit_record["rk3_platt_b"] == RAGTRUTH_GENRM_RK3_PLATT_B
    assert load_ragtruth_profile(audit_mode="rk3_deep_faithfulness").to_dict() == rk3_prof.to_dict()
    assert RAGTRUTH_GENRM_RK3_PROFILE["platt_a"] == 1.0
    assert RAGTRUTH_GENRM_RK3_PROFILE["platt_b"] == 0.0

    with GenRMScorer(engine=eng, audit_mode="rk3_deep_faithfulness") as sc_cal:
        p_cal = sc_cal.score_ragtruth_faithfulness(items)
        for pr, pc in zip(p_raw, p_cal, strict=True):
            raw_lo = math.log(pr / (1.0 - pr))
            exp_lo = RAGTRUTH_GENRM_RK3_PLATT_A * raw_lo + RAGTRUTH_GENRM_RK3_PLATT_B
            exp_p = 1.0 / (1.0 + math.exp(-exp_lo))
            assert pc == pytest.approx(exp_p, abs=1e-12)
            assert pc > pr

        # P1-3: CalibrationProfile.apply(p_cal, from_probs=True) MUST NOT double-scale!
        re_applied = rk3_prof.apply(np.asarray(p_cal, dtype=np.float64), from_probs=True)
        assert np.allclose(re_applied, np.asarray(p_cal, dtype=np.float64), atol=1e-6)

        # Forward isolation: RK3 scorer + stock RAGTRUTH_GENRM_PROFILE fails closed to 'uncertain'.
        stock_prof = load_ragtruth_profile()
        stock_res = sc_cal.decide_ragtruth_faithfulness(items, profile=stock_prof)
        assert all(r.verdict == "uncertain" for r in stock_res)
        assert all(
            r.fingerprint is not None
            and r.fingerprint.get("audit_mode") == "rk3_deep_faithfulness"
            and r.fingerprint.get("rk3_platt_a") == RAGTRUTH_GENRM_RK3_PLATT_A
            and r.fingerprint.get("rk3_platt_b") == RAGTRUTH_GENRM_RK3_PLATT_B
            and r.fingerprint.get("cache_precision") == "stateless"
            for r in stock_res
        )

        # Matched RK3 profile with default (rk3_platt_a, rk3_platt_b) answers cleanly!
        matched_rk3_prof = CalibrationProfile(
            model_id="mlx-community/Qwen3.5-4B-OptiQ-4bit",
            task_key="ragtruth",
            method="platt",
            platt_a=1.0,
            platt_b=0.0,
            threshold=0.0,
            noise_band=0.0,
            fingerprint=dict(stock_res[0].fingerprint or {}),
            verified_on=({"mlx_version": "0.32.5", "chip_family": "M5", "macos_build": "26B131"},),
            on_mismatch="uncertain",
        )
        ok_res = sc_cal.decide_ragtruth_faithfulness(items, profile=matched_rk3_prof)
        assert all(r.verdict in ("yes", "no") and r.reason is None for r in ok_res)

    # 3. P1-2: Custom (rk3_platt_a=1.0, rk3_platt_b=0.0) MUST fail closed to 'uncertain' against BOTH
    #    load_ragtruth_rk3_profile() AND matched_rk3_prof!
    with GenRMScorer(
        engine=eng,
        audit_mode="rk3_deep_faithfulness",
        rk3_platt_a=1.0,
        rk3_platt_b=0.0,
    ) as sc_custom_platt:
        custom_vs_builtin = sc_custom_platt.decide_ragtruth_faithfulness(items, profile=rk3_prof)
        custom_vs_matched = sc_custom_platt.decide_ragtruth_faithfulness(items, profile=matched_rk3_prof)
        assert all(r.verdict == "uncertain" for r in custom_vs_builtin)
        assert all(r.verdict == "uncertain" for r in custom_vs_matched)
        assert custom_vs_matched[0].fingerprint is not None
        assert custom_vs_matched[0].fingerprint["rk3_platt_a"] == 1.0
        assert custom_vs_matched[0].fingerprint["rk3_platt_b"] == 0.0

    # 4. P2-9 Reverse isolation: Stock audit_mode=None scorer + matched_rk3_prof / load_ragtruth_rk3_profile()
    #    MUST fail closed to 'uncertain', and stock fingerprint MUST NOT contain audit_mode/rk3_platt keys!
    with GenRMScorer(engine=eng, batch_size=1, audit_mode=None) as sc_stock:
        rev_builtin = sc_stock.decide_ragtruth_faithfulness(items, profile=rk3_prof)
        rev_matched = sc_stock.decide_ragtruth_faithfulness(items, profile=matched_rk3_prof)
        assert all(r.verdict == "uncertain" for r in rev_builtin)
        assert all(r.verdict == "uncertain" for r in rev_matched)
        fp_stock = rev_matched[0].fingerprint
        assert fp_stock is not None
        assert "audit_mode" not in fp_stock
        assert "rk3_platt_a" not in fp_stock
        assert "rk3_platt_b" not in fp_stock

    # 5. Missing forward_hidden_stateless_rk3 raises clean TypeError.
    bad_eng = SimpleNamespace(_lock=threading.Lock(), tokenizer=_SimpleTok(), model=SimpleNamespace())
    with GenRMScorer(engine=bad_eng, audit_mode="rk3_deep_faithfulness") as sc_bad:
        with pytest.raises(TypeError, match="forward_hidden_stateless_rk3"):
            sc_bad.score_ragtruth_faithfulness(items[:1])

    # 6. P2-8: Combining prefix_tree + audit_mode emits warning pointing at caller file and bypasses tree.
    pt = PrefixTree(chunk_tokens=64, byte_budget=1 << 20, admission_min_hits=1)
    with GenRMScorer(engine=eng, prefix_tree=pt, audit_mode="rk3_deep_faithfulness") as sc_pt:
        with warnings.catch_warnings(record=True) as caught_pt:
            warnings.simplefilter("always")
            out_pt = sc_pt.score_ragtruth_faithfulness(items[:1])
            assert len(out_pt) == 1
        assert len(caught_pt) == 1
        assert "bypasses prefix_tree" in str(caught_pt[0].message)
        assert caught_pt[0].filename == __file__
    assert pt.node_count == 0
