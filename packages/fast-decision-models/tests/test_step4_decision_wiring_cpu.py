"""Pure-CPU tests for Step 4 wiring (`fs-i2l5`):
- constraints.py wired into RewardModelScorer.score_best_of_k & GenRMScorer.score_best_of_k
- CLI subcommands for check-constraints, review-queue, route-fewshot, detect-packets, triage-tail, route-labels
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fast_decision_models.cli import build_parser, main
from fast_decision_models.genrm import GenRMScorer
from fast_decision_models.reward_model import RewardModelScorer


def test_constraints_wired_into_reward_model_and_genrm_scorers() -> None:
    """Verify deterministic constraint checking promotes the constraint-passing candidate in both scorers."""
    prompt = "Write a response that contains the exact keyword 'VERIFIED_TOKEN' and has at least 5 words."
    cand_bad = "Short wrong reply."
    cand_good = "This complete response includes VERIFIED_TOKEN clearly."

    # 1. RewardModelScorer.score_best_of_k (fake pointwise scorer prefers cand_bad by raw score!)
    rm = RewardModelScorer.__new__(RewardModelScorer)
    rm.reuse_prompt_cache = False
    rm._owns_hw = False
    rm._fingerprint = {}
    rm.profile = RewardModelScorer().profile
    rm._score_one = lambda _p, c: (2.0, 5) if c == cand_bad else (1.0, 7)  # type: ignore[assignment]

    res_checked = rm.score_best_of_k([(prompt, [cand_bad, cand_good])], verify_constraints=True)
    assert res_checked[0].best_idx == 1

    res_raw = rm.score_best_of_k([(prompt, [cand_bad, cand_good])], verify_constraints=False)
    assert res_raw[0].best_idx == 0

    # 2. GenRMScorer.score_best_of_k (fake choice scorer prefers cand_bad by raw prob!)
    gm = GenRMScorer.__new__(GenRMScorer)
    gm.score_choice_logprob = lambda prompts, labels, **_kw: [[0.8, 0.2] for _ in prompts]  # type: ignore[method-assign]
    g_checked = gm.score_best_of_k([(prompt, [cand_bad, cand_good])], verify_constraints=True)
    assert g_checked[0].best_idx == 1

    g_raw = gm.score_best_of_k([(prompt, [cand_bad, cand_good])], verify_constraints=False)
    assert g_raw[0].best_idx == 0


def test_decision_models_cli_subcommands_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercise all 6 newly wired CLI subcommands on real synthetic inputs (0 GPU)."""
    # 1. check-constraints
    rc = main([
        "check-constraints",
        "--prompt", "Include the word 'ALPHA' in your reply.",
        "--candidate", "Nothing matching here.",
        "--candidate", "Here is ALPHA right on target.",
        "--scores", "0.9,0.5",
    ])
    assert rc == 0
    cc_out = json.loads(capsys.readouterr().out)
    assert cc_out["constraints_detected"] >= 1
    assert cc_out["best_idx"] == 1

    # 2. detect-packets
    pkt_in = tmp_path / "pages.json"
    pkt_in.write_text(
        json.dumps([
            "INVOICE #1001\nPage 1 of 2\nAcme Corp billing summary.",
            "INVOICE #1001\nPage 2 of 2\nTotal due: $500.00.",
            "PURCHASE ORDER #99\nPage 1 of 1\nNew document header.",
        ]),
        encoding="utf-8",
    )
    assert main(["detect-packets", "--input", str(pkt_in)]) == 0
    pkt_out = json.loads(capsys.readouterr().out)
    assert "is_packet" in pkt_out and isinstance(pkt_out["candidates"], list)

    # 3. triage-tail
    tail_in = tmp_path / "tail.json"
    tail_in.write_text(
        json.dumps([
            {"id": "t1", "text": "municipal zoning permit variance section 42 application"},
            {"id": "t2", "text": "municipal zoning permit variance section 42 approval"},
            {"id": "t3", "text": "maritime cargo shipping manifest container weight bill"},
        ]),
        encoding="utf-8",
    )
    assert main(["triage-tail", "--input", str(tail_in)]) == 0
    tail_out = json.loads(capsys.readouterr().out)
    assert tail_out["total_items"] == 3 and tail_out["num_clusters"] >= 1

    # 4. review-queue
    rq_in = tmp_path / "rq.json"
    rq_in.write_text(
        json.dumps([
            {"record_id": "r1", "parsed": {"total": "100"}, "valid_json": True, "valid_schema": True},
            {"record_id": "r2", "parsed": {"total": "???"}, "valid_json": True, "valid_schema": False},
        ]),
        encoding="utf-8",
    )
    assert main(["review-queue", "--input", str(rq_in)]) == 0
    rq_out = json.loads(capsys.readouterr().out)
    assert rq_out["summary"]["total"] == 2
    assert any(d["record_id"] == "r2" and d["escalate"] for d in rq_out["decisions"])

    # 5. route-fewshot (end-to-end prototype routing + CROQ conformal sets)
    tr_in = tmp_path / "train.json"
    tr_in.write_text(
        json.dumps([
            {"label": "billing", "vector": [1.0, 0.0, 0.0, 0.0]},
            {"label": "billing", "vector": [0.98, 0.05, 0.0, 0.0]},
            {"label": "shipping", "vector": [0.0, 1.0, 0.0, 0.0]},
            {"label": "shipping", "vector": [0.05, 0.98, 0.0, 0.0]},
            {"label": "legal", "vector": [0.0, 0.0, 1.0, 0.0]},
            {"label": "legal", "vector": [0.0, 0.05, 0.98, 0.0]},
        ]),
        encoding="utf-8",
    )
    q_in = tmp_path / "queries.json"
    q_in.write_text(
        json.dumps([
            {"vector": [0.99, 0.02, 0.0, 0.0]},
            {"vector": [0.0, 0.99, 0.02, 0.0]},
        ]),
        encoding="utf-8",
    )
    assert main(["route-fewshot", "--train-file", str(tr_in), "--query-file", str(q_in)]) == 0
    fs_out = json.loads(capsys.readouterr().out)
    assert len(fs_out) == 2
    assert fs_out[0]["top1_label"] == "billing"
    assert fs_out[1]["top1_label"] == "shipping"

    # 6. route-labels (end-to-end zero-shot taxonomy retrieval via hash embedder)
    lbl_in = tmp_path / "labels.json"
    lbl_in.write_text(
        json.dumps([
            {"label": "invoice_payment", "description": "billing invoice amount due payment"},
            {"label": "shipping_manifest", "description": "cargo maritime container freight bill"},
            {"label": "zoning_permit", "description": "municipal zoning variance permit application"},
        ]),
        encoding="utf-8",
    )
    assert main([
        "route-labels",
        "--labels", str(lbl_in),
        "--query", "billing invoice payment amount due",
        "--top-k", "2",
        "--embedder", "hash",
    ]) == 0
    lr_out = json.loads(capsys.readouterr().out)
    assert len(lr_out) == 2
    assert lr_out[0]["label"] == "invoice_payment"

    # Parser defaults check
    p = build_parser()
    assert p.parse_args(["route-fewshot", "--train-file", "tr.json", "--query-file", "q.json"]).alpha == 0.10
    assert p.parse_args(["route-labels", "--labels", "l.json", "--query", "hello", "--top-k", "3"]).embedder == "eg2"
