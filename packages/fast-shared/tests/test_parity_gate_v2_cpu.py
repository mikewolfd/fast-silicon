"""Pure-CPU unit tests for ``fast_shared.outcome_eval.parity_gate_v2`` (zero MLX imports)."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from fast_shared.outcome_eval.parity_gate_v2 import (
    DEFAULT_TAU_LOGIT,
    DEFAULT_TAU_MARGIN,
    DEFAULT_TOP_K,
    build_nonce_prompt,
    compute_diagnostic_exact_string_parity,
    evaluate_first_divergence_top_k,
    evaluate_gate_v2_from_logit_arrays,
    evaluate_nonce_canary,
    evaluate_parity_gate_v2,
    evaluate_parity_probe_receipt,
    evaluate_reuse_exactness,
    evaluate_teacher_forced_closeness,
    make_client_nonces,
    token_rank_in_logits,
    top2_from_logits,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PARITY_GATE_V2_PATH = (
    REPO_ROOT / "packages" / "fast-shared" / "src" / "fast_shared" / "outcome_eval" / "parity_gate_v2.py"
)
PROBE_RECEIPT_PATH = (
    REPO_ROOT / "scratch" / "steal_retro" / "p2_rolling_prefix" / "parity_probe_receipt.json"
)


def _assert_json_roundtrip(obj: dict) -> None:
    encoded = json.dumps(obj)
    decoded = json.loads(encoded)
    assert isinstance(decoded, dict)


def _make_base_logits(steps: int = 8, vocab: int = 16, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.normal(loc=0.0, scale=1.0, size=(steps, vocab)).astype(np.float32)
    # Give every step a clear margin (~2.0) by default so tests control exact tie steps explicitly.
    for t in range(steps):
        mat[t] = np.linspace(-2.0, 0.0, vocab, dtype=np.float32)
        mat[t, t % vocab] = 3.0
        mat[t, (t + 1) % vocab] = 1.0
    return mat


# ---------------------------------------------------------------------------
# Architectural & primitive invariants
# ---------------------------------------------------------------------------
def test_parity_gate_v2_has_zero_mlx_imports() -> None:
    tree = ast.parse(PARITY_GATE_V2_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "mlx" not in imported
    assert "torch" not in imported
    assert "scipy" not in imported


def test_top2_and_rank_primitives() -> None:
    row = np.array([1.0, 5.0, 4.5, 2.0], dtype=np.float32)
    t1, v1, t2, v2 = top2_from_logits(row)
    assert (t1, t2) == (1, 2)
    assert pytest.approx(v1 - v2, abs=1e-6) == 0.5
    assert token_rank_in_logits(row, 1) == 0
    assert token_rank_in_logits(row, 2) == 1
    assert token_rank_in_logits(row, 3) == 2
    assert token_rank_in_logits(row, 0) == 3

    # Exact tie at top-1 gives lowest index and 0.0 margin, both rank 0.
    tie_row = np.array([1.0, 5.0, 5.0, 2.0], dtype=np.float32)
    t1, v1, t2, v2 = top2_from_logits(tie_row)
    assert (t1, t2) == (1, 2)
    assert v1 - v2 == 0.0
    assert token_rank_in_logits(tie_row, 1) == 0
    assert token_rank_in_logits(tie_row, 2) == 0


# ---------------------------------------------------------------------------
# Clean passing cases
# ---------------------------------------------------------------------------
def test_clean_exact_match_gate_v2_passes() -> None:
    ref_logits = _make_base_logits(steps=6, vocab=12)
    cand_logits = ref_logits.copy()
    toks = [int(np.argmax(ref_logits[t])) for t in range(ref_logits.shape[0])]
    kv_ref = {"client_0": [np.ones((4, 8), dtype=np.float32)]}
    kv_cand = {"client_0": [np.ones((4, 8), dtype=np.float32)]}

    res = evaluate_gate_v2_from_logit_arrays(
        ref_logits,
        cand_logits,
        toks,
        toks,
        reuse_ref_tokens={"client_0": toks},
        reuse_cand_tokens={"client_0": toks},
        reuse_ref_logits={"client_0": ref_logits},
        reuse_cand_logits={"client_0": cand_logits},
        reuse_ref_kv=kv_ref,
        reuse_cand_kv=kv_cand,
    )
    _assert_json_roundtrip(res)
    assert res["passed"] is True
    assert res["verdict"] == "PASS"
    assert res["gates"]["reuse_bit_exact_same_geometry"] is True
    assert res["gates"]["forced_logits_close"] is True
    assert res["gates"]["check_logprobs_close_top2"] is True
    assert res["checks"]["reuse_exactness"]["token_diff_count"] == 0
    assert res["checks"]["reuse_exactness"]["max_abs_dlogit"] == 0.0
    assert res["checks"]["reuse_exactness"]["max_abs_kv_diff"] == 0.0
    assert res["checks"]["teacher_forced"]["worst_max_abs_dlogit"] == 0.0
    assert res["checks"]["first_divergence"]["n_identical"] == 1
    assert res["exact_string_parity"]["gating"] is False
    assert res["exact_string_parity"]["all_a_vs_b_exact"] is True


def test_benign_near_tie_flip_within_margin_and_top2_passes() -> None:
    ref_logits = _make_base_logits(steps=6, vocab=12)
    # Create a near-tie at step 3: token 3 = 3.0, token 4 = 2.7 (margin = 0.30 <= 0.75).
    ref_logits[3, 3] = 3.0
    ref_logits[3, 4] = 2.7

    cand_logits = ref_logits.copy()
    # Benign 0.45-logit perturbation flips top-1 and top-2 at step 3 (within tau_logit=1.5).
    cand_logits[3, 3] = 2.65
    cand_logits[3, 4] = 3.05

    ref_toks = [int(np.argmax(ref_logits[t])) for t in range(6)]
    cand_toks = list(ref_toks)
    cand_toks[3] = 4
    # Free-run tokens diverge arbitrarily AFTER step 3 (e.g., different continuation).
    cand_toks[4] = 11
    cand_toks[5] = 10

    # Also build separate free-run logits with huge differences AFTER step 3 to confirm
    # Check 3 stops comparing at the first divergence step (t=3).
    free_cand_logits = cand_logits.copy()
    free_cand_logits[4] = -50.0
    free_cand_logits[4, 11] = 50.0
    free_cand_logits[5] = -50.0
    free_cand_logits[5, 10] = 50.0

    res = evaluate_gate_v2_from_logit_arrays(
        ref_logits,
        cand_logits,
        ref_toks,
        cand_toks,
        free_ref_logits=ref_logits,
        free_cand_logits=free_cand_logits,
    )
    _assert_json_roundtrip(res)
    assert res["passed"] is True
    assert res["verdict"] == "PASS"
    assert res["checks"]["teacher_forced"]["n_flips"] == 1
    assert res["checks"]["teacher_forced"]["n_failing_flips"] == 0
    assert res["checks"]["teacher_forced"]["worst_max_abs_dlogit"] <= DEFAULT_TAU_LOGIT
    assert res["checks"]["teacher_forced"]["worst_flip_ref_margin"] <= DEFAULT_TAU_MARGIN
    fd = res["checks"]["first_divergence"]["per_key"]["seq_0"]
    assert fd["passed"] is True
    assert fd["first_diff_t"] == 3
    assert fd["cand_pick_rank_in_ref"] == 1
    assert fd["ref_pick_rank_in_cand"] == 1
    # Exact parity is 0/1, yet strictly non-gating.
    assert res["exact_string_parity"]["gating"] is False
    assert res["exact_string_parity"]["all_a_vs_b_exact"] is False


def test_multi_run_nonce_canary_pass() -> None:
    cids = ("client_0", "client_1", "client_2", "client_3")
    nonces = make_client_nonces(cids)
    assert len(set(nonces.values())) == 4
    prompt = build_nonce_prompt("Explain mergesort.", nonces["client_0"])
    assert nonces["client_0"] in prompt

    observations = []
    for run_idx in range(4):
        for wave in ("turn1", "turn2"):
            observations.append(
                {
                    "run_id": f"run_{run_idx}",
                    "wave": wave,
                    "clients": {
                        cid: {
                            "status": 200,
                            "text": f"{nonces[cid]} Clean answer for {cid} on {wave}.",
                        }
                        for cid in cids
                    },
                }
            )

    res = evaluate_nonce_canary(observations, nonces)
    _assert_json_roundtrip(res)
    assert res["passed"] is True
    assert res["total_waves"] == 8
    assert res["total_checks"] == 32
    assert res["passed_checks"] == 32
    assert res["missing_own_count"] == 0
    assert res["cross_client_leak_count"] == 0
    assert res["failures"] == []


# ---------------------------------------------------------------------------
# Every failure mode
# ---------------------------------------------------------------------------
def test_check1_fails_on_nonzero_reuse_token_logit_or_kv_diff() -> None:
    toks = {"c0": [1, 2, 3, 4]}
    logits = {"c0": _make_base_logits(steps=4, vocab=8)}
    kv = {"c0": {"k": np.ones((2, 4), dtype=np.float32), "v": np.ones((2, 4), dtype=np.float32)}}

    # Token mismatch
    bad_tok = evaluate_reuse_exactness(ref_tokens=toks, cand_tokens={"c0": [1, 2, 9, 4]})
    assert bad_tok["passed"] is False
    assert bad_tok["token_diff_count"] == 1

    # Non-zero logit diff (even tiny 1e-4 fails bit-exact tol=0.0)
    cand_logits = {"c0": logits["c0"].copy()}
    cand_logits["c0"][2, 1] += 1e-4
    bad_logit = evaluate_reuse_exactness(ref_logits=logits, cand_logits=cand_logits)
    assert bad_logit["passed"] is False
    assert bad_logit["max_abs_dlogit"] > 0.0

    # Non-zero KV diff (raw tensor)
    cand_kv = {"c0": {"k": kv["c0"]["k"].copy(), "v": kv["c0"]["v"].copy()}}
    cand_kv["c0"]["v"][0, 1] += 0.5
    bad_kv = evaluate_reuse_exactness(ref_kv=kv, cand_kv=cand_kv)
    assert bad_kv["passed"] is False
    assert bad_kv["max_abs_kv_diff"] == pytest.approx(0.5)

    # Non-zero KV diff (probe layer-diff list format)
    bad_kv_rows = evaluate_reuse_exactness(
        max_abs_kv_diff_by_client={
            "client_0": [
                {"layer": 0, "ring": True, "k": {"max_abs": 1.25}, "v": {"max_abs": 0.8}},
            ]
        }
    )
    assert bad_kv_rows["passed"] is False
    assert bad_kv_rows["max_abs_kv_diff"] == pytest.approx(1.25)

    # Empty inputs must fail (never vacuous pass)
    assert evaluate_reuse_exactness()["passed"] is False
    assert evaluate_reuse_exactness(ref_tokens={}, cand_tokens={})["passed"] is False


def test_check2_fails_when_dlogit_exceeds_tau_logit() -> None:
    ref_logits = _make_base_logits(steps=5, vocab=10)
    cand_logits = ref_logits.copy()
    # Perturb a non-top1 entry by 1.6 > 1.5 without flipping argmax.
    cand_logits[2, 9] += 1.6

    res = evaluate_teacher_forced_closeness(ref_logits=ref_logits, cand_logits=cand_logits)
    _assert_json_roundtrip(res)
    assert res["passed"] is False
    assert res["n_flips"] == 0
    assert res["worst_max_abs_dlogit"] == pytest.approx(1.6, abs=1e-4)
    assert any("tau_logit" in f for f in res["failures"])


def test_check2_fails_on_flip_at_large_margin() -> None:
    ref_logits = _make_base_logits(steps=5, vocab=10)
    # Step 1: top1=1 at 3.0, top2=2 at 2.0 -> ref_margin = 1.0 > tau_margin=0.75.
    ref_logits[1, 1] = 3.0
    ref_logits[1, 2] = 2.0

    cand_logits = ref_logits.copy()
    # Shift both by <= 0.6 so max_abs_dlogit <= 1.5, yet flip token 1 <-> token 2 (both top-2).
    cand_logits[1, 1] = 2.4
    cand_logits[1, 2] = 2.6

    res = evaluate_teacher_forced_closeness(ref_logits=ref_logits, cand_logits=cand_logits)
    _assert_json_roundtrip(res)
    assert res["passed"] is False
    assert res["worst_max_abs_dlogit"] <= DEFAULT_TAU_LOGIT
    assert res["n_flips"] == 1
    assert res["n_failing_flips"] == 1
    assert res["worst_flip_ref_margin"] == pytest.approx(1.0, abs=1e-4)
    assert res["flips"][0]["cand_pick_rank_in_ref"] == 1
    assert res["flips"][0]["ref_pick_rank_in_cand"] == 1
    assert res["flips"][0]["passed"] is False


def test_check2_and_check3_fail_on_flip_outside_top2() -> None:
    ref_logits = _make_base_logits(steps=4, vocab=10)
    # Step 2: top1=2 (3.0), top2=3 (2.8), rank-2 token=7 (2.5). Margin is small (0.2 <= 0.75).
    ref_logits[2, 2] = 3.0
    ref_logits[2, 3] = 2.8
    ref_logits[2, 7] = 2.5

    cand_logits = ref_logits.copy()
    # Perturb token 7 up by 0.6 (within tau_logit=1.5) so candidate picks token 7 (rank 2 in ref!).
    cand_logits[2, 7] = 3.1

    ref_toks = [int(np.argmax(ref_logits[t])) for t in range(4)]
    cand_toks = [int(np.argmax(cand_logits[t])) for t in range(4)]
    assert ref_toks[2] == 2
    assert cand_toks[2] == 7

    res = evaluate_gate_v2_from_logit_arrays(ref_logits, cand_logits, ref_toks, cand_toks)
    _assert_json_roundtrip(res)
    assert res["passed"] is False
    assert res["gates"]["forced_logits_close"] is False
    assert res["gates"]["check_logprobs_close_top2"] is False
    assert res["checks"]["teacher_forced"]["flips"][0]["cand_pick_rank_in_ref"] == 2
    assert res["checks"]["first_divergence"]["per_key"]["seq_0"]["cand_pick_rank_in_ref"] == 2


def test_check2_and_check3_reject_non_finite_logits() -> None:
    ref_logits = _make_base_logits(steps=3, vocab=8)
    cand_logits = ref_logits.copy()
    cand_logits[1, 0] = np.nan

    c2 = evaluate_teacher_forced_closeness(ref_logits=ref_logits, cand_logits=cand_logits)
    assert c2["passed"] is False
    assert any("non-finite" in f for f in c2["failures"])

    c3 = evaluate_first_divergence_top_k(
        ref_tokens=[0, 1, 2],
        cand_tokens=[0, 5, 2],
        ref_logits=ref_logits,
        cand_logits=cand_logits,
    )
    assert c3["passed"] is False
    assert any("non-finite" in f for f in c3["failures"])


def test_nonce_canary_fails_on_missing_own_nonce() -> None:
    nonces = make_client_nonces(("client_0", "client_1"))
    obs = [
        {
            "run_id": "run_0",
            "wave": "turn2",
            "clients": {
                "client_0": {"status": 200, "text": f"{nonces['client_0']} Mergesort answer."},
                "client_1": {"status": 200, "text": "B-tree answer without session code."},
            },
        }
    ]
    res = evaluate_nonce_canary(obs, nonces)
    _assert_json_roundtrip(res)
    assert res["passed"] is False
    assert res["missing_own_count"] == 1
    assert res["cross_client_leak_count"] == 0


def test_nonce_canary_catches_cross_client_leak_on_run2_when_run1_passed() -> None:
    cids = ("client_0", "client_1", "client_2")
    nonces = make_client_nonces(cids)
    obs = [
        {
            "run_id": "run_1_B",
            "wave": "turn2",
            "clients": {cid: {"status": 200, "text": f"{nonces[cid]} ok"} for cid in cids},
        },
        {
            "run_id": "run_2_B",
            "wave": "turn2",
            "clients": {
                "client_0": {"status": 200, "text": f"{nonces['client_0']} ok"},
                # Subtle cross-slot leak on run 2 only: client_1 echoes own code AND leaks client_0's code!
                "client_1": {
                    "status": 200,
                    "text": f"{nonces['client_1']} leaked {nonces['client_0']} answer",
                },
                "client_2": {"status": 200, "text": f"{nonces['client_2']} ok"},
            },
        },
    ]
    res = evaluate_nonce_canary(obs, nonces)
    _assert_json_roundtrip(res)
    assert res["passed"] is False
    assert res["per_wave"][0]["passed"] is True
    assert res["per_wave"][1]["passed"] is False
    assert res["cross_client_leak_count"] == 1
    assert res["per_wave"][1]["clients"]["client_1"]["leaked_from"] == ["client_0"]
    assert any("run_2_B/turn2/client_1" in f and "cross-client" in f for f in res["failures"])


def test_nonce_canary_rejects_duplicate_or_substring_nonces() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_nonce_canary({"c0": "X", "c1": "X"}, {"c0": "CODE", "c1": "CODE"})
    with pytest.raises(ValueError, match="substring"):
        evaluate_nonce_canary({"c0": "AB", "c1": "ABC"}, {"c0": "AB", "c1": "ABC"})


def test_diagnostic_exact_string_parity_catches_run1_divergence_missed_by_run0_only() -> None:
    base_clients = {
        "client_0": {"text": "Answer 0"},
        "client_1": {"text": "Answer 1"},
        "client_2": {"text": "Answer 2"},
        "client_3": {"text": "Answer 3"},
    }
    diverged_run1 = copy.deepcopy(base_clients)
    diverged_run1["client_2"]["text"] = "Answer 2 (different wording after near-tie)"

    arm_a_runs = [
        {"run_id": "A_0", "clients": copy.deepcopy(base_clients)},
        {"run_id": "A_3", "clients": copy.deepcopy(base_clients)},
    ]
    arm_b_runs = [
        {"run_id": "B_1", "clients": copy.deepcopy(base_clients)},  # matches A_0 4/4!
        {"run_id": "B_2", "clients": diverged_run1},  # diverges on client_2!
    ]

    diag = compute_diagnostic_exact_string_parity(arm_a_runs, arm_b_runs)
    _assert_json_roundtrip(diag)
    assert diag["gating"] is False
    assert diag["total_a_vs_b_pairs"] == 4
    # Naive run[0] vs run[0] saw 4/4, but full A x B sees min=3 and all_a_vs_b_exact=False.
    by_pair = {p["pair_id"]: p for p in diag["a_vs_b_pairs"]}
    assert by_pair["A_0_vs_B_1"]["matched_clients"] == 4
    assert by_pair["A_0_vs_B_2"]["matched_clients"] == 3
    assert diag["min_matched_clients"] == 3
    assert diag["max_matched_clients"] == 4
    assert diag["all_a_vs_b_exact"] is False
    assert diag["all_a_vs_a_exact"] is True
    assert diag["all_b_vs_b_exact"] is False

    # And passing this non-exact diagnostic into Gate v2 does NOT fail Gate v2 when core checks pass.
    c1 = evaluate_reuse_exactness(ref_tokens={"c0": [1, 2]}, cand_tokens={"c0": [1, 2]})
    logits = _make_base_logits(steps=4, vocab=8)
    c2 = evaluate_teacher_forced_closeness(ref_logits=logits, cand_logits=logits)
    toks = [int(np.argmax(logits[t])) for t in range(4)]
    c3 = evaluate_first_divergence_top_k(
        ref_tokens=toks, cand_tokens=toks, ref_logits=logits, cand_logits=logits
    )
    gate = evaluate_parity_gate_v2(
        reuse_exactness=c1,
        teacher_forced=c2,
        first_divergence=c3,
        exact_string_parity=diag,
    )
    _assert_json_roundtrip(gate)
    assert gate["passed"] is True
    assert gate["verdict"] == "PASS"
    assert gate["exact_string_parity"]["all_a_vs_b_exact"] is False


def test_combined_gate_fails_when_any_required_check_fails_or_missing() -> None:
    logits = _make_base_logits(steps=3, vocab=8)
    toks = [int(np.argmax(logits[t])) for t in range(3)]
    c1_ok = evaluate_reuse_exactness(ref_tokens={"s": toks}, cand_tokens={"s": toks})
    c2_ok = evaluate_teacher_forced_closeness(ref_logits=logits, cand_logits=logits)
    c3_ok = evaluate_first_divergence_top_k(ref_tokens=toks, cand_tokens=toks, ref_logits=logits, cand_logits=logits)

    # Missing required Check 1 fails
    missing_c1 = evaluate_parity_gate_v2(teacher_forced=c2_ok, first_divergence=c3_ok)
    assert missing_c1["passed"] is False
    assert missing_c1["gates"]["reuse_bit_exact_same_geometry"] is False

    # Failing optional nonce canary still fails overall gate when supplied
    nonces = make_client_nonces(("c0",))
    bad_nonce = evaluate_nonce_canary({"c0": "no code here"}, nonces)
    with_bad_nonce = evaluate_parity_gate_v2(
        reuse_exactness=c1_ok,
        teacher_forced=c2_ok,
        first_divergence=c3_ok,
        nonce_canary=bad_nonce,
    )
    assert with_bad_nonce["passed"] is False
    assert with_bad_nonce["gates"]["nonce_canary_all_runs"] is False


# ---------------------------------------------------------------------------
# Integration check against live probe receipt (skips cleanly if scratch absent)
# ---------------------------------------------------------------------------
def test_evaluate_real_parity_probe_receipt_if_present() -> None:
    if not PROBE_RECEIPT_PATH.is_file():
        pytest.skip(f"Optional scratch receipt not present: {PROBE_RECEIPT_PATH.name}")

    receipt = json.loads(PROBE_RECEIPT_PATH.read_text(encoding="utf-8"))
    res = evaluate_parity_probe_receipt(receipt, mode="base")
    _assert_json_roundtrip(res)
    assert res["passed"] is True
    assert res["verdict"] == "PASS"
    assert res["gates"]["reuse_bit_exact_same_geometry"] is True
    assert res["gates"]["forced_logits_close"] is True
    assert res["gates"]["check_logprobs_close_top2"] is True
    assert res["checks"]["teacher_forced"]["worst_max_abs_dlogit"] == pytest.approx(0.95129, abs=1e-4)
    assert res["checks"]["teacher_forced"]["worst_max_abs_dlogit"] <= DEFAULT_TAU_LOGIT
    assert res["checks"]["reuse_exactness"]["token_diff_count"] == 0
    assert res["checks"]["reuse_exactness"]["max_abs_dlogit"] == 0.0
    assert res["checks"]["reuse_exactness"]["max_abs_kv_diff"] == 0.0
    assert res["exact_string_parity"]["gating"] is False
    assert res["exact_string_parity"]["all_a_vs_b_exact"] is False

    # Mutating a single layer KV diff in B_r1 client_3 must fail Check 1 deterministically.
    mutated = copy.deepcopy(receipt)
    mutated["modes"]["base"]["configs"]["B_r1"]["forced"]["kv_diff_vs_A_like"]["client_3"][0]["k"]["max_abs"] = 2.5
    bad = evaluate_parity_probe_receipt(mutated, mode="base")
    assert bad["passed"] is False
    assert bad["gates"]["reuse_bit_exact_same_geometry"] is False
    assert bad["checks"]["reuse_exactness"]["max_abs_kv_diff"] == pytest.approx(2.5)


def test_evaluate_promotion_gates_enforces_parity_gate_v2_when_present() -> None:
    from fast_shared.outcome_eval import evaluate_promotion_gates

    base = {
        "objective_score_e2e": 0.90,
        "effective_outcome_per_sec": 10.0,
        "n_items": 4,
        "per_item_effective_scores": [0.9, 0.9, 0.9, 0.9],
        "memory_4bucket_gb": {"combined_with_model_mapped_gb": 8.0},
        "diagnostics": {"repeat_loop_count": 0},
    }
    cand_pass = {
        **base,
        "effective_outcome_per_sec": 12.0,
        "diagnostics": {
            "repeat_loop_count": 0,
            "parity_gate_v2": {
                "passed": True,
                "verdict": "PASS",
                "gates": {
                    "reuse_bit_exact_same_geometry": True,
                    "forced_logits_close": True,
                    "check_logprobs_close_top2": True,
                },
            },
        },
    }
    ev_ok = evaluate_promotion_gates(base, cand_pass, profile="lossless", host_mem_gb=48.0)
    assert ev_ok.verdict == "PASS"
    assert ev_ok.gate1_quality_pass is True

    cand_fail = {
        **base,
        "effective_outcome_per_sec": 12.0,
        "parity_gate_v2": {
            "passed": False,
            "verdict": "FAIL",
            "gates": {
                "reuse_bit_exact_same_geometry": False,
                "forced_logits_close": True,
                "nonce_canary_all_runs": False,
            },
        },
    }
    ev_fail = evaluate_promotion_gates(base, cand_fail, profile="lossless", host_mem_gb=48.0)
    assert ev_fail.verdict == "FAIL"
    assert ev_fail.gate1_quality_pass is False
    assert any("parity_gate_v2" in r and "reuse_bit_exact_same_geometry" in r for r in ev_fail.reasons)

    # Without parity_gate_v2 attached, behavior is unchanged.
    ev_absent = evaluate_promotion_gates(base, {**base, "effective_outcome_per_sec": 12.0}, profile="lossless", host_mem_gb=48.0)
    assert ev_absent.verdict == "PASS"
