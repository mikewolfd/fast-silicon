#!/usr/bin/env python3
"""H1 Bounded Wild-Card (fs-ujap): Multi-Domain Zipf-KKT + Cold-Expert Floor & NoLiMa Strict Audit.

Tests whether calibrating per-expert routing traffic pi_{l,e} on a 100% leak-free 4-domain corpus
(NanoSciFact + RAGTruth + IFEval/JSONSchemaBench + MATH-500 cal[0:8], with DuoRate median imputation
for unvisited experts) and/or adding frequency dampening (gamma=0.5) or an L24-25 factual-layer floor
recovers strict NoLiMa 8K recall (>= 5/6, oQ4e parity) while preserving:
  - Balanced N=50 MATH-500 Pass@1 >= 37/50 (74.0%) with 0/50 cap hits
  - MQAR 8K = 100% (4/4)
  - Active weight RAM <= 16.95 GiB (24 GB Base M5 zero-swap residency)
  - <= 1.02x decode latency (same ZeroSyncMixedBitSwitchGLU + moe_route_b1_fp32 kernel)

Usage:
    python run_h1_multidomain_nolima.py --mode dry_check
    python run_h1_multidomain_nolima.py --mode all
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
W3IE_DIR = PAPER_DIR / "exp_w3ie_per_expert_metal"
N50_DIR = PAPER_DIR / "exp_qwen4_n50_eval"
MATH_DIR = PAPER_DIR / "exp_2994_math500"
OUT_DIR = PAPER_DIR / "exp_h1_multidomain_nolima"

for _p in (str(W3IE_DIR), str(N50_DIR), str(MATH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# =============================================================================
# 1. Strict Primary-Entity NoLiMa Scorer (Catches Distractor-Quote Leaks)
# =============================================================================

_NOLIMA_NON_CHAR_BOLD = frozenset({
    "kiasma", "kiasma museum", "helsinki", "finland",
    "the european central bank", "european central bank", "frankfurt", "germany",
    "witbank", "south africa", "museum", "africa",
})


def score_nolima_strict(
    response: str,
    gold_answers: list[str],
) -> dict[str, Any]:
    """Audit NoLiMa completion against both official `contains` and strict primary-entity match.

    Catches false-positive `contains` hits where the model explicitly asserts a WRONG character
    (e.g., `**Muriel**` or `**Anda**`) and merely quotes the needle sentence containing the gold name.
    """
    resp = (response or "").strip()
    contains_ok = any(g in resp for g in gold_answers)
    if not resp:
        return {"contains": 0.0, "strict": 0.0, "quote_leak_fp": False, "primary_entity": None}

    # Case 1: Clean direct short answer (<= 5 words, no prose hedging)
    words = resp.split()
    if len(words) <= 5:
        strict_ok = contains_ok
        return {
            "contains": float(contains_ok),
            "strict": float(strict_ok),
            "quote_leak_fp": False,
            "primary_entity": resp.strip("*. \n"),
        }

    # Strip trailing *Note: ...* commentary before inspecting primary assertion
    resp_no_notes = re.split(r"\n\s*\*?Note:", resp, maxsplit=1)[0]
    resp_no_quotes = re.sub(r'"[^"]*"', '""', resp_no_notes)

    # Extract bolded candidate character entities outside quotes (ignoring known places/orgs or long clauses)
    bold_hits = [
        m.strip(" .,:;\"'")
        for m in re.findall(r"\*\*([^*]{2,48})\*\*", resp_no_quotes)
    ]
    char_bolds = [
        b for b in bold_hits
        if b.lower() not in _NOLIMA_NON_CHAR_BOLD
        and len(b.split()) <= 3
        and not any(loc in b.lower() for loc in ("museum", "bank", "witbank", "helsinki", "frankfurt", "south africa"))
    ]

    primary_entity: str | None = None
    if char_bolds:
        primary_entity = char_bolds[0]
    else:
        m_char = re.search(
            r"(?:the character(?: who [^,.\n]{0,60}? is)?|answer is)\s+\*{0,2}([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\*{0,2}",
            resp_no_quotes,
        )
        if m_char:
            primary_entity = m_char.group(1).strip()

    if primary_entity is not None:
        strict_ok = any(g.lower() in primary_entity.lower() for g in gold_answers)
    else:
        # No competing wrong character asserted outside quotes: check if gold answer appears cleanly
        strict_ok = any(g in resp_no_notes for g in gold_answers)
        if strict_ok:
            primary_entity = next((g for g in gold_answers if g in resp_no_notes), None)

    return {
        "contains": float(contains_ok),
        "strict": float(strict_ok),
        "quote_leak_fp": bool(contains_ok and not strict_ok),
        "primary_entity": primary_entity,
    }


def _find_first(pattern: str) -> Path:
    hits = sorted(glob.glob(os.path.expanduser(pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"No cached dataset match for {pattern}")
    return Path(hits[0])


def load_multidomain_cal_texts() -> list[dict[str, str]]:
    """Build 32 strictly leak-free 4-domain prompts (0% overlap with NoLiMa, MQAR, MATH-500 N=50, Cat-4)."""
    import pyarrow.parquet as pq
    import exp_util as eu

    items: list[dict[str, str]] = []

    # Domain 1: NanoSciFact encyclopedic/scientific corpus (8 docs)
    sci_p = _find_first("~/.cache/huggingface/hub/datasets--sentence-transformers--NanoBEIR-en/snapshots/**/NanoSciFact-*.parquet")
    sci_tbl = pq.read_table(sci_p)
    sci_col = "text" if "text" in sci_tbl.column_names else sci_tbl.column_names[-1]
    step_s = max(1, sci_tbl.num_rows // 8)
    for i in range(8):
        txt = str(sci_tbl[sci_col][i * step_s].as_py()).strip()
        items.append({"domain": "science_encyclopedia", "text": f"Scientific passage:\n{txt}"})

    # Domain 2: RAGTruth news/QA/summarization prose (8 docs spread across task_types)
    rag_p = _find_first("~/.cache/huggingface/hub/datasets--wandb--RAGTruth-processed/snapshots/**/test-*.parquet")
    rag_tbl = pq.read_table(rag_p)
    step_r = max(1, rag_tbl.num_rows // 8)
    for i in range(8):
        idx = i * step_r
        q = str(rag_tbl["query"][idx].as_py()).strip()
        c = str(rag_tbl["context"][idx].as_py()).strip()[:900]
        o = str(rag_tbl["output"][idx].as_py()).strip()[:400]
        items.append({"domain": "news_qa_prose", "text": f"{q}\n\n{c}\n\nAnswer:\n{o}"})

    # Domain 3: IFEval general world-knowledge instructions (4) + JSONSchemaBench Github_hard (4)
    if_p = _find_first("~/.cache/huggingface/hub/datasets--google--IFEval/snapshots/**/ifeval_input_data.jsonl")
    if_rows = [json.loads(ln) for ln in if_p.read_text().splitlines() if ln.strip()]
    for i in range(4):
        p = str(if_rows[i * 25]["prompt"]).strip()
        items.append({"domain": "general_instruct", "text": f"<|im_start|>user\n{p}\n<|im_end|>\n<|im_start|>assistant\n"})

    js_p = _find_first("~/.cache/huggingface/hub/datasets--epfl-dlab--JSONSchemaBench/snapshots/**/test-*.parquet")
    js_tbl = pq.read_table(js_p)
    js_col = "json_schema" if "json_schema" in js_tbl.column_names else js_tbl.column_names[0]
    step_j = max(1, js_tbl.num_rows // 4)
    for i in range(4):
        sc = str(js_tbl[js_col][i * step_j].as_py()).strip()[:900]
        items.append({"domain": "structured_json", "text": f"JSON Schema specification:\n{sc}"})

    # Domain 4: MATH-500 calibration split [0:8] (strictly disjoint from kl_eval[16:24] and test N=50!)
    math_cal = eu.load_math500_stratified(16)[:8]
    for it in math_cal:
        items.append({"domain": "math_cot", "text": eu.format_math500_cot_sequence(it)})

    assert len(items) == 32
    return items


def build_allocations_from_pi(
    pi_multi: np.ndarray,
    kl_frozen_layer: np.ndarray,
    expert_D: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Construct H1a (3.20b pure multi-domain), H1b (3.20b gamma=0.5), and H1c (3.25b L24-25 floor + multi)."""
    L, E = pi_multi.shape
    assert (L, E) == (40, 256)

    # DuoRate (2610.13328 p.156) median imputation for any remaining unvisited experts!
    pi_imputed = np.zeros_like(pi_multi, dtype=np.float64)
    n_unvisited = int(np.sum(pi_multi == 0.0))
    for l in range(L):
        nz = pi_multi[l][pi_multi[l] > 0.0]
        med = float(np.median(nz)) if nz.size > 0 else (1.0 / E)
        row = np.where(pi_multi[l] > 0.0, pi_multi[l], med)
        pi_imputed[l] = row / np.sum(row)

    def _pack_alloc(scores: np.ndarray, total_hot: int, *, force_full_layers: tuple[int, ...] = ()) -> dict[str, Any]:
        hot_mask = np.zeros((L, E), dtype=bool)
        for fl in force_full_layers:
            hot_mask[fl, :] = True
        rem = total_hot - int(np.sum(hot_mask))
        assert rem >= 0
        cand_scores = np.where(hot_mask, -1.0, scores).reshape(-1)
        if rem > 0:
            top_idx = np.argpartition(cand_scores, -rem)[-rem:]
            hot_mask.reshape(-1)[top_idx] = True

        n_hot = np.zeros((L,), dtype=np.int32)
        new_to_old = np.zeros((L, E), dtype=np.int32)
        old_to_new = np.zeros((L, E), dtype=np.int32)
        for l in range(L):
            h_ids = np.where(hot_mask[l])[0]
            c_ids = np.where(~hot_mask[l])[0]
            # Sort hot by descending score, cold by descending score
            h_ids = h_ids[np.argsort(scores[l, h_ids])[::-1]]
            c_ids = c_ids[np.argsort(scores[l, c_ids])[::-1]]
            order = np.concatenate([h_ids, c_ids]).astype(np.int32)
            inv = np.argsort(order).astype(np.int32)
            n_hot[l] = len(h_ids)
            new_to_old[l] = order
            old_to_new[l] = inv

        avg_bits = 3.0 + float(np.sum(n_hot)) / float(L * E)
        return {
            "n_hot": n_hot,
            "new_to_old": new_to_old,
            "old_to_new": old_to_new,
            "avg_bits": round(avg_bits, 4),
            "n_hot_total": int(np.sum(n_hot)),
            "hot_mask": hot_mask,
        }

    # H1a: exact Eq. (6) KKT scores on multi-domain pi (gamma=1.0), iso-storage 3.20 bpw (2048 slots)
    s_multi_1 = np.zeros((L, E), dtype=np.float64)
    s_multi_05 = np.zeros((L, E), dtype=np.float64)
    for l in range(L):
        w1 = pi_imputed[l] * expert_D[l]
        s_multi_1[l] = kl_frozen_layer[l] * (w1 / max(float(np.sum(w1)), 1e-12))
        w05 = np.sqrt(pi_imputed[l]) * expert_D[l]
        s_multi_05[l] = kl_frozen_layer[l] * (w05 / max(float(np.sum(w05)), 1e-12))

    # H1a: 3.20 bpw (2048 slots) pure multi-domain Zipf-KKT
    # H1b: 3.20 bpw (2048 slots) dampened multi-domain Zipf-KKT (gamma=0.5)
    # H1c: 3.25 bpw (2560 slots = L24+L25 full 4-bit [512] + 2048 multi-domain Zipf on remaining 38L)
    return {
        "meta": {
            "unvisited_multi": n_unvisited,
            "unvisited_multi_frac": round(n_unvisited / float(L * E), 5),
        },
        "h1a_multi_320": _pack_alloc(s_multi_1, 2048),
        "h1b_damp_320": _pack_alloc(s_multi_05, 2048),
        "h1c_floor_325": _pack_alloc(s_multi_1, 2560, force_full_layers=(24, 25)),
    }


def run_dry_check() -> None:
    """Zero-GPU pre-flight check: verify dataset loader, strict NoLiMa scorer on all 5 saved arms, and allocation math."""
    from fast_qwen4.tokenizer import Qwen4Tokenizer
    import exp_util as eu
    import run_qwen4_n50_and_8k as n50

    print("[DryCheck] 1. Loading 32 multi-domain calibration prompts...")
    cal_items = load_multidomain_cal_texts()
    by_dom: dict[str, int] = {}
    for it in cal_items:
        by_dom[it["domain"]] = by_dom.get(it["domain"], 0) + 1
    print("  Domain counts:", by_dom)

    tok = Qwen4Tokenizer(eu.QWEN4_DIR)
    tok_lens = [len(tok.encode(it["text"])) for it in cal_items]
    print(f"  Token lengths: min={min(tok_lens)}, med={int(np.median(tok_lens))}, max={max(tok_lens)}")

    print("\n[DryCheck] 2. Auditing strict_nolima_score on all 5 saved paper2 arms (0s GPU)...")
    fixtures = n50.build_n50_and_8k_fixtures(tok)
    nl_cases = fixtures["retrieval_8k"][:6]
    for arm in ["oq4e", "oq3e", "layer_kkt", "zipf_kkt_metal", "zipf_kkt_metal_fp32r_fused"]:
        d = json.loads((N50_DIR / f"arm_{arm}.json").read_text())
        raws = d["raw_outputs"]["retrieval_8k"][:6]
        c_sum = s_sum = fp_sum = 0
        details = []
        for idx, (case, txt) in enumerate(zip(nl_cases, raws)):
            res = score_nolima_strict(txt, list(case["gold_answers"]))
            c_sum += int(res["contains"])
            s_sum += int(res["strict"])
            fp_sum += int(res["quote_leak_fp"])
            if res["quote_leak_fp"] or not res["strict"]:
                details.append(f"[{idx}:ent={res['primary_entity']},c={int(res['contains'])},s={int(res['strict'])},fp={int(res['quote_leak_fp'])}]")
        print(f"  {arm:28s}: contains={c_sum}/6  strict={s_sum}/6  quote_leak_fp={fp_sum}  misses={details}")

    # Assert exact forensic targets
    d_lk = json.loads((N50_DIR / "arm_layer_kkt.json").read_text())["raw_outputs"]["retrieval_8k"][5]
    d_zm = json.loads((N50_DIR / "arm_zipf_kkt_metal.json").read_text())["raw_outputs"]["retrieval_8k"][5]
    d_q4 = json.loads((N50_DIR / "arm_oq4e.json").read_text())["raw_outputs"]["retrieval_8k"][5]
    assert score_nolima_strict(d_lk, list(nl_cases[5]["gold_answers"]))["quote_leak_fp"] is True
    assert score_nolima_strict(d_zm, list(nl_cases[5]["gold_answers"]))["quote_leak_fp"] is True
    assert score_nolima_strict(d_q4, list(nl_cases[5]["gold_answers"]))["strict"] == 1.0

    print("\n[DryCheck] 3. Testing allocation math on synthetic pi_multi...")
    npz = np.load(W3IE_DIR / "zipf_kkt_indices.npz")
    allocs = build_allocations_from_pi(npz["cal_pi"], npz["kl_frozen_layer"], npz["expert_D"])
    for k in ("h1a_multi_320", "h1b_damp_320", "h1c_floor_325"):
        a = allocs[k]
        print(f"  {k:16s}: avg_bits={a['avg_bits']} n_hot_total={a['n_hot_total']} L24={a['n_hot'][24]} L25={a['n_hot'][25]} min={a['n_hot'].min()} max={a['n_hot'].max()}")
    assert allocs["h1c_floor_325"]["n_hot"][24] == 256 and allocs["h1c_floor_325"]["n_hot"][25] == 256
    # Verify exact live API signatures (zero GPU, prevents post-lock surprises!)
    import inspect
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.ple import DiskBackedShardedEmbedding
    import exp3_qwen4_e2e_bench as exp3

    sig_eng = inspect.signature(FastQwen4Engine.__init__)
    sig_chat = inspect.signature(FastQwen4Engine.chat)
    assert "model" in sig_eng.parameters and "tokenizer" in sig_eng.parameters and "load_mtp" in sig_eng.parameters
    assert "enable_thinking" in sig_chat.parameters and "speculative" in sig_chat.parameters
    assert hasattr(DiskBackedShardedEmbedding, "lookup_cpu")
    assert hasattr(exp3, "_format_math_prompt")
    print("[DryCheck] ALL CHECKS + API SIGNATURES PASSED (0 GPU bytes used).")


# =============================================================================
# 2. GPU Subprocess Modes (Calibrate, Screen Arm, Confirm Winner)
# =============================================================================


def run_calibrate() -> dict[str, Any]:
    """Run 32-prompt (4,096-token) multi-domain FP32-router calibration on Qwen4-35B-A3B-oQ4e-mtp."""
    import mlx.core as mx
    from fast_qwen4.tokenizer import Qwen4Tokenizer
    import exp_util as eu
    import exp1_fp32_router_ablation as exp1
    import run_qwen4_n50_and_8k as n50

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    swap_start = eu.read_swap_mib()
    t0 = time.perf_counter()

    tok = Qwen4Tokenizer(eu.QWEN4_DIR)
    cal_items = load_multidomain_cal_texts()
    rows = []
    for it in cal_items:
        ids = tok.encode(it["text"])[:128]
        if len(ids) < 128:
            ids = ids + [tok.endoftext_id] * (128 - len(ids))
        rows.append(ids)
    # 8 batches of 4 x 128 = 4,096 tokens
    hosts = [np.asarray(rows[i : i + 4], dtype=np.int32) for i in range(0, 32, 4)]

    with eu.gpu_lock("h1_multidomain_calibrate") as lock_info:
        mx.reset_peak_memory()
        model = n50._load_clean_qwen4()
        t_fwd0 = time.perf_counter()

        counts = np.zeros((40, 256), dtype=np.int64)
        for h_arr in hosts:
            ple_d = {}
            for li, table in model.ple_embeddings.items():
                emb = table.lookup_cpu(h_arr)[0]
                mx.eval(emb)
                ple_d[li] = emb
            out = exp1.forward_qwen4_custom(
                model,
                mx.array(h_arr, dtype=mx.int32),
                ple_d,
                router_dtype="fp32",
                record_routing=True,
                record_margins=False,
            )
            for l in range(40):
                tk = np.asarray(out["topk"][l]).reshape(-1)
                np.add.at(counts[l], tk, 1)
            del out, ple_d
            mx.clear_cache()

        fwd_sec = time.perf_counter() - t_fwd0

        # Also save matched oQ4e (FP32 router) 1,024-tok held-out MATH-500 logits for fast KL eval
        eval_items = eu.load_math500_stratified(24)[16:24]
        eval_rows = []
        for it in eval_items:
            ids = tok.encode(eu.format_math500_cot_sequence(it))[:128]
            if len(ids) < 128:
                ids = ids + [tok.endoftext_id] * (128 - len(ids))
            eval_rows.append(ids)
        eval_hosts = [np.asarray(eval_rows[i : i + 4], dtype=np.int32) for i in range(0, 8, 4)]
        z_all = []
        for h_arr in eval_hosts:
            ple_d = {}
            for li, table in model.ple_embeddings.items():
                emb = table.lookup_cpu(h_arr)[0]
                mx.eval(emb)
                ple_d[li] = emb
            ev = exp1.forward_qwen4_custom(
                model,
                mx.array(h_arr, dtype=mx.int32),
                ple_d,
                router_dtype="fp32",
                record_routing=False,
                record_margins=False,
            )
            z = model.lm_head(ev["mixed_final"].reshape(-1, model.config.hidden_size)).astype(mx.bfloat16)
            z_u16 = z.view(mx.uint16)
            mx.eval(z_u16)
            z_all.append(np.asarray(z_u16))
            del ev, ple_d, z, z_u16
            mx.clear_cache()
        np.savez(OUT_DIR / "_oq4e_eval_ref_fp32r.npz", z_bf16_u16=np.stack(z_all, axis=0))

        mem_end = eu.mem_snapshot(swap_start)

    pi_multi = counts.astype(np.float64) / np.maximum(counts.sum(axis=-1, keepdims=True), 1)
    orig = np.load(W3IE_DIR / "zipf_kkt_indices.npz")
    allocs = build_allocations_from_pi(pi_multi, orig["kl_frozen_layer"], orig["expert_D"])

    # Compute Gini & overlap diagnostics vs math-only Zipf-KKT
    math_hot = np.zeros((40, 256), dtype=bool)
    for l in range(40):
        nh = int(orig["n_hot"][l])
        math_hot[l, orig["new_to_old"][l, :nh]] = True

    def _gini(x: np.ndarray) -> float:
        xs = np.sort(x.reshape(-1))
        n = xs.size
        idx = np.arange(1, n + 1)
        return float((2.0 * np.sum(idx * xs)) / (n * np.sum(xs)) - (n + 1.0) / n)

    summary = {
        "n_cal_prompts": 32,
        "n_cal_tokens": 4096,
        "domains": ["science_encyclopedia(8)", "news_qa_prose(8)", "general_instruct(4)", "structured_json(4)", "math_cot(8)"],
        "cal_forward_sec": round(fwd_sec, 2),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "unvisited_math_only": int(np.sum(orig["cal_pi"] == 0.0)),
        "unvisited_math_only_frac": round(float(np.mean(orig["cal_pi"] == 0.0)), 5),
        "unvisited_multidomain": allocs["meta"]["unvisited_multi"],
        "unvisited_multidomain_frac": allocs["meta"]["unvisited_multi_frac"],
        "gini_math_only": round(_gini(orig["cal_pi"]), 4),
        "gini_multidomain": round(_gini(pi_multi), 4),
        "allocations": {},
        "mem_end": mem_end,
        "lock_info": lock_info,
    }

    for name in ("h1a_multi_320", "h1b_damp_320", "h1c_floor_325"):
        a = allocs[name]
        inter = int(np.sum(a["hot_mask"] & math_hot))
        union = int(np.sum(a["hot_mask"] | math_hot))
        np.savez(
            OUT_DIR / f"{name}.npz",
            n_hot=a["n_hot"],
            new_to_old=a["new_to_old"],
            old_to_new=a["old_to_new"],
            pi_multi=pi_multi,
            kl_frozen_layer=orig["kl_frozen_layer"],
            expert_D=orig["expert_D"],
        )
        summary["allocations"][name] = {
            "avg_bits": a["avg_bits"],
            "n_hot_total": a["n_hot_total"],
            "n_hot_min": int(a["n_hot"].min()),
            "n_hot_max": int(a["n_hot"].max()),
            "n_hot_L24": int(a["n_hot"][24]),
            "n_hot_L25": int(a["n_hot"][25]),
            "jaccard_vs_math_zipf": round(inter / max(union, 1), 4),
            "overlap_with_math_zipf_slots": inter,
        }

    (OUT_DIR / "calibration_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def apply_h1_arm_in_place(model, arm: str) -> dict[str, Any]:
    """Apply an H1 .npz allocation + Metal v2 + fused FP32 router in-place with zero RAM spike.

    Leaves any layer with n_hot == 256 on native 4-bit _SwitchGLU (zero permutation, zero copy).
    """
    import mlx.core as mx
    import mixed_bit_metal_kernel as mbk
    import run_qwen4_n50_and_8k as n50

    npz = np.load(OUT_DIR / f"{arm}.npz")
    n_hot_arr = npz["n_hot"]
    new_to_old = npz["new_to_old"]
    cfg = n50._load_best_metal_cfg()
    gu_pp = int(cfg.get("gu_pairs_per_sg", 2))
    gu_ns = int(cfg.get("gu_num_sgs", 2))
    gu_bf = bool(cfg.get("gu_bf16_xsh", True))
    dn_rp = int(cfg.get("dn_rows_per_sg", 8))
    dn_ns = int(cfg.get("dn_num_sgs", 4))
    dn_bf = bool(cfg.get("dn_bf16_xsh", True))
    use_sort_b8 = bool(cfg.get("b8_use_sort", False))
    m_on_x_sorted = bool(cfg.get("b8_m_on_x", False))
    fused_sw = bool(cfg.get("fused_swiglu_kernel", True))

    L = len(model.layers)
    full_q4_layers: list[int] = []
    for l in range(L):
        layer = model.layers[l]
        n_hot = int(n_hot_arr[l])
        if n_hot == 256:
            # Native 4-bit layer: leave untouched for zero overhead on both decode and 8K prefill!
            full_q4_layers.append(l)
            continue

        if n_hot == 0:
            # Pure 3-bit layer: quantize in place on native _SwitchGLU for fastest 8K prefill!
            sw = layer.mlp.switch_mlp
            for ep in (sw.gate_up_proj, sw.down_proj):
                w_bf = mx.dequantize(
                    ep.weight, ep.scales, ep.get("biases"),
                    group_size=ep.spec["group_size"], bits=ep.spec["bits"],
                    mode=ep.spec["mode"], dtype=mx.bfloat16,
                )
                wq, sc, bi = mx.quantize(w_bf, group_size=64, bits=3, mode="affine")
                mx.eval(wq, sc, bi)
                ep.weight, ep.scales, ep.biases = wq, sc, bi
                ep.spec = {"group_size": 64, "bits": 3, "mode": "affine"}
                del w_bf
            if (l + 1) % 8 == 0:
                gc.collect()
                mx.clear_cache()
            continue

        sw = layer.mlp.switch_mlp
        order = new_to_old[l]
        hot_ids = mx.array(order[:n_hot], dtype=mx.int32)
        cold_ids = mx.array(order[n_hot:], dtype=mx.int32)

        ord_mx = mx.array(order, dtype=mx.int32)
        layer.mlp.gate.weight = mx.contiguous(mx.take(layer.mlp.gate.weight, ord_mx, axis=0))
        mx.eval(layer.mlp.gate.weight)

        def _split_ep(ep):
            if n_hot > 0:
                w4 = mx.contiguous(mx.take(ep.weight, hot_ids, axis=0))
                s4 = mx.contiguous(mx.take(ep.scales, hot_ids, axis=0))
                b4 = mx.contiguous(mx.take(ep.biases, hot_ids, axis=0))
                mx.eval(w4, s4, b4)
                hot_t = (w4, s4, b4)
            else:
                hot_t = None
            w_c_q4 = mx.take(ep.weight, cold_ids, axis=0)
            s_c_q4 = mx.take(ep.scales, cold_ids, axis=0)
            b_c_q4 = mx.take(ep.biases, cold_ids, axis=0)
            w_c_bf = mx.dequantize(
                w_c_q4, s_c_q4, b_c_q4,
                group_size=64, bits=4, mode="affine", dtype=mx.bfloat16,
            )
            w3, s3, b3 = mx.quantize(w_c_bf, group_size=64, bits=3, mode="affine")
            w3, s3, b3 = mx.contiguous(w3), mx.contiguous(s3), mx.contiguous(b3)
            mx.eval(w3, s3, b3)
            del w_c_q4, s_c_q4, b_c_q4, w_c_bf
            return hot_t, (w3, s3, b3)

        hot_gu, cold_gu = _split_ep(sw.gate_up_proj)
        hot_dn, cold_dn = _split_ep(sw.down_proj)

        layer.mlp.switch_mlp = mbk.ZeroSyncMixedBitSwitchGLU(
            n_hot, hot_gu, hot_dn, cold_gu, cold_dn,
            fused_swiglu_kernel=fused_sw,
            sort_threshold_m=(64 if use_sort_b8 else 10**9),
            dn_rows_per_sg=dn_rp,
            gu_pairs_per_sg=gu_pp,
            m_on_x_sorted=m_on_x_sorted,
        )
        layer.mlp.switch_mlp._gu_num_sgs = gu_ns
        layer.mlp.switch_mlp._dn_num_sgs = dn_ns
        layer.mlp.switch_mlp._gu_bf16_xsh = gu_bf
        layer.mlp.switch_mlp._dn_bf16_xsh = dn_bf
        del sw
        if (l + 1) % 8 == 0:
            gc.collect()
            mx.clear_cache()

    n50.attach_fused_fp32_router(model)
    gc.collect()
    mx.clear_cache()
    mx.synchronize()

    avg_bits = 3.0 + float(np.sum(n_hot_arr)) / float(L * 256)
    return {
        "arm": arm,
        "avg_expert_bits": round(avg_bits, 4),
        "n_hot_total": int(np.sum(n_hot_arr)),
        "full_q4_layers": full_q4_layers,
        "fp32_router": True,
        "fused_fp32_router": True,
    }


def eval_kl_vs_oq4e_ref(model, tok) -> dict[str, float]:
    """Evaluate exact 1,024-tok held-out MATH-500 KL_free & top-1 vs matched oQ4e (FP32 router) ref."""
    import mlx.core as mx
    from fast_qwen4.hc import hc_write
    import exp_util as eu

    ref_path = OUT_DIR / "_oq4e_eval_ref_fp32r.npz"
    ref = np.load(ref_path)
    z_ref_all = ref["z_bf16_u16"]
    items = eu.load_math500_stratified(24)[16:24]
    rows = []
    for it in items:
        ids = tok.encode(eu.format_math500_cot_sequence(it))[:128]
        if len(ids) < 128:
            ids = ids + [tok.endoftext_id] * (128 - len(ids))
        rows.append(ids)
    hosts = [np.asarray(rows[i : i + 4], dtype=np.int32) for i in range(0, 8, 4)]

    kl_sum = 0.0
    t1_sum = 0.0
    n_tok = 0
    for bi, h_arr in enumerate(hosts):
        ple_d = {}
        for li, table in model.ple_embeddings.items():
            emb = table.lookup_cpu(h_arr)[0]
            mx.eval(emb)
            ple_d[li] = emb
        c = model.config
        hidden = mx.tile(model.embed_tokens(mx.array(h_arr, dtype=mx.int32)), (1, 1, c.hc_count))
        for i, layer in enumerate(model.layers):
            if layer.ple is not None:
                hidden = hidden + layer.ple(hidden, ple_d[i].astype(hidden.dtype), None)
            mixed, streams, gates = layer.attn_hyper_connection(hidden)
            branch = layer.linear_attn(mixed, None) if layer.is_linear else layer.self_attn(mixed, cache=None)
            hidden = hc_write(streams, branch, gates)
            mixed, streams, gates = layer.mlp_hyper_connection(hidden)
            mlp_out = layer.mlp(mixed)
            hidden = hc_write(streams, mlp_out, gates)
            if (i + 1) % 8 == 0:
                mx.async_eval(hidden)
        mixed_final = model.hyper_connection_mixer(hidden)
        z_q = model.lm_head(mixed_final.reshape(-1, c.hidden_size)).astype(mx.float32)
        z_r = mx.array(z_ref_all[bi], dtype=mx.uint16).view(mx.bfloat16).astype(mx.float32)
        lp_r = z_r - mx.logsumexp(z_r, axis=-1, keepdims=True)
        lp_q = z_q - mx.logsumexp(z_q, axis=-1, keepdims=True)
        p_r = mx.exp(lp_r)
        kl = mx.maximum(mx.sum(p_r * (lp_r - lp_q), axis=-1), 0.0)
        t1 = (mx.argmax(z_r, axis=-1) == mx.argmax(z_q, axis=-1)).astype(mx.float32)
        kl_v, t1_v = mx.sum(kl), mx.sum(t1)
        mx.eval(kl_v, t1_v)
        kl_sum += float(kl_v.item())
        t1_sum += float(t1_v.item())
        n_tok += int(z_r.shape[0])
        del hidden, mixed_final, z_q, z_r, ple_d
        mx.clear_cache()

    return {
        "kl_free_vs_oq4e_fp32r": round(kl_sum / n_tok, 5),
        "top1_agree_vs_oq4e_fp32r": round(t1_sum / n_tok, 5),
        "n_tokens": n_tok,
    }


def run_screen_arm(arm: str, *, include_math50: bool = False) -> dict[str, Any]:
    """Run isolated subprocess evaluating NoLiMa 8K (N=6) + MQAR 8K (N=4) + KL (+ optional N=50 MATH-500)."""
    import mlx.core as mx
    from fast_qwen4.engine import FastQwen4Engine
    from fast_qwen4.rung2_eval import score_qwen4_gdn_suite
    from fast_qwen4.tokenizer import Qwen4Tokenizer
    import exp_util as eu
    import run_qwen4_n50_and_8k as n50

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    swap_start = eu.read_swap_mib()
    t0 = time.perf_counter()

    tok = Qwen4Tokenizer(eu.QWEN4_DIR)
    fixtures = n50.build_n50_and_8k_fixtures(tok)
    out: dict[str, Any] = {"arm": arm, "include_math50": include_math50}

    with eu.gpu_lock(f"h1_{arm}_{'full' if include_math50 else 'screen'}") as lock_info:
        mx.reset_peak_memory()
        t_ld = time.perf_counter()
        model = n50._load_clean_qwen4()
        meta = apply_h1_arm_in_place(model, arm)
        out["load_and_patch_sec"] = round(time.perf_counter() - t_ld, 2)
        out["arm_meta"] = meta
        out["mem_after_patch"] = eu.mem_snapshot(swap_start)
        print(
            f"[H1:{arm}] Patched in {out['load_and_patch_sec']:.1f}s | bits={meta['avg_expert_bits']} "
            f"| mlx_active={out['mem_after_patch']['mlx_active_gib']:.2f} GiB | OS_phys={out['mem_after_patch']['phys_footprint_gib']:.2f} GiB",
            flush=True,
        )

        # Held-out 1,024-tok KL vs oQ4e
        out["heldout_kl"] = eval_kl_vs_oq4e_ref(model, tok)
        print(f"[H1:{arm}] Held-out KL={out['heldout_kl']}", flush=True)

        # Clean B=1 decode & T=256 prefill speed
        prompt_str = (
            "<|im_start|>user\n"
            "Explain step by step how B-trees, LSM-trees, and hash indexes differ in write amplification, "
            "read amplification, range scan latency, and compaction overhead on modern NVMe SSDs.\n"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_ids = tok.encode(prompt_str)
        while len(p_ids) < 256:
            p_ids = p_ids + tok.encode(" Include concrete engineering trade-offs and cache effects.")
        p_ids = p_ids[:256]
        pref_s, dec_s = [], []
        for r in range(3):  # 1 warmup + 2 timed
            n_dec = 16 if r == 0 else 48
            p_np = np.asarray([p_ids], dtype=np.int32)
            cache = model.make_cache(256 + n_dec + 16, batch_size=1)
            mx.synchronize()
            tp0 = time.perf_counter()
            h = model.forward_hidden(mx.array(p_np, dtype=mx.int32), cache, host_token_ids=p_np)
            _, tid = model.lm_head_argmax(h[:, -1:, :])
            mx.eval(tid)
            mx.synchronize()
            tp1 = time.perf_counter()
            cur = int(tid.item())
            for _ in range(2):
                nx = np.array([[cur]], dtype=np.int32)
                hd = model.forward_hidden(mx.array(nx, dtype=mx.int32), cache, host_token_ids=nx)
                _, tid = model.lm_head_argmax(hd)
                mx.eval(tid)
                cur = int(tid.item())
            mx.synchronize()
            td0 = time.perf_counter()
            for _ in range(n_dec):
                nx = np.array([[cur]], dtype=np.int32)
                hd = model.forward_hidden(mx.array(nx, dtype=mx.int32), cache, host_token_ids=nx)
                _, tid = model.lm_head_argmax(hd)
                mx.eval(tid)
                cur = int(tid.item())
            mx.synchronize()
            td1 = time.perf_counter()
            if r > 0:
                pref_s.append(256.0 / (tp1 - tp0))
                dec_s.append(n_dec / (td1 - td0))
            del cache
            mx.clear_cache()
        out["clean_e2e_speed"] = {
            "decode_tok_s_med": round(float(np.median(dec_s)), 2),
            "prefill_256_tok_s_med": round(float(np.median(pref_s)), 2),
        }
        print(f"[H1:{arm}] Clean speed: {out['clean_e2e_speed']}", flush=True)

        import exp3_qwen4_e2e_bench as exp3

        engine = FastQwen4Engine(model=model, tokenizer=tok, load_mtp=False)
        try:
            # 8K Retrieval: exact original 6 NoLiMa + 4 MQAR
            gdn_cases = fixtures["retrieval_8k"]
            t_r0 = time.perf_counter()
            gdn_outs = []
            for idx, case in enumerate(gdn_cases):
                res = engine.chat(
                    [{"role": "user", "content": case["prompt"]}],
                    enable_thinking=False,
                    max_tokens=int(case["max_tokens"]),
                    temperature=0.0,
                    speculative=False,
                )
                mx.synchronize()
                txt = res.text or ""
                gdn_outs.append(txt)
                if idx < 6:
                    sc = score_nolima_strict(txt, list(case["gold_answers"]))
                    print(
                        f"  NoLiMa[{idx}] gold={case['gold_answers'][0]:8s} contains={int(sc['contains'])} "
                        f"strict={int(sc['strict'])} fp={int(sc['quote_leak_fp'])} ent={sc['primary_entity']} "
                        f"| raw={txt.replace(chr(10), ' ')[:90]!r}",
                        flush=True,
                    )
            ret_wall = time.perf_counter() - t_r0
            gdn_eval = score_qwen4_gdn_suite(gdn_cases, gdn_outs)
            bd = gdn_eval["breakdown_by_suite_length"]
            strict_rows = [
                score_nolima_strict(gdn_outs[i], list(gdn_cases[i]["gold_answers"]))
                for i in range(6)
            ]
            out["retrieval_8k"] = {
                "breakdown": bd,
                "nolima_contains_n": int(sum(r["contains"] for r in strict_rows)),
                "nolima_strict_n": int(sum(r["strict"] for r in strict_rows)),
                "nolima_strict_rate": round(sum(r["strict"] for r in strict_rows) / 6.0, 6),
                "nolima_quote_leak_fp": int(sum(r["quote_leak_fp"] for r in strict_rows)),
                "nolima_per_item": strict_rows,
                "wall_sec": round(ret_wall, 2),
                "raw_outputs": gdn_outs,
            }
            print(
                f"[H1:{arm}] 8K Retrieval ({ret_wall:.1f}s): NoLiMa contains={out['retrieval_8k']['nolima_contains_n']}/6 "
                f"strict={out['retrieval_8k']['nolima_strict_n']}/6 (fp={out['retrieval_8k']['nolima_quote_leak_fp']}), "
                f"MQAR={bd['mqar_8192']['mean_score']*100:.1f}%",
                flush=True,
            )

            # Optional full N=50 MATH-500 confirmation (identical prompt & SymPy grading to Paper #2)
            if include_math50:
                math_items = fixtures["math500"]
                t_m0 = time.perf_counter()
                m_texts, m_frs, m_toks = [], [], []
                for idx, it in enumerate(math_items):
                    msgs = [{"role": "user", "content": exp3._format_math_prompt(it)}]
                    res = engine.chat(
                        msgs,
                        enable_thinking=False,
                        max_tokens=1024,
                        temperature=0.0,
                        speculative=False,
                    )
                    mx.synchronize()
                    m_texts.append(res.text or "")
                    m_frs.append(res.finish_reason or "stop")
                    m_toks.append(int(res.completion_tokens))
                    if (idx + 1) % 10 == 0:
                        print(f"  [H1:{arm}] MATH-500 {idx+1}/50 ({time.perf_counter()-t_m0:.1f}s)", flush=True)
                m_wall = time.perf_counter() - t_m0
                m_graded = n50.grade_math500_symbolic(math_items, m_texts, m_frs, m_toks)
                m_graded["wall_sec"] = round(m_wall, 2)
                out["math500_n50"] = m_graded
                print(
                    f"[H1:{arm}] MATH-500 N=50: {m_graded['n_correct']}/50 ({m_graded['pass_at_1']*100:.1f}%) "
                    f"levels={m_graded['level_counts']} mean_tok={m_graded['mean_tokens']} cap={m_graded['n_cap_hit']}/50",
                    flush=True,
                )

            out["mem_end"] = eu.mem_snapshot(swap_start)
            out["total_wall_sec"] = round(time.perf_counter() - t0, 2)
            out["lock_info"] = lock_info
        finally:
            engine.close()
            del engine, model
            gc.collect()
            mx.clear_cache()

    tag = "confirm" if include_math50 else "screen"
    (OUT_DIR / f"{arm}_{tag}.json").write_text(json.dumps(out, indent=2))
    return out


def run_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    script = str(Path(__file__).resolve())

    # 1. Calibrate (isolated subprocess)
    print("=== Stage 1: Multi-Domain Calibration ===", flush=True)
    subprocess.run([py, script, "--mode", "calibrate"], check=True)

    # 2. Screen all 3 H1 arms on 8K NoLiMa + MQAR + KL (isolated fresh subprocesses)
    screen_arms = ["h1a_multi_320", "h1b_damp_320", "h1c_floor_325"]
    screen_results = {}
    for arm in screen_arms:
        print(f"\n=== Stage 2: Screen {arm} ===", flush=True)
        subprocess.run([py, script, "--mode", "screen", "--arm", arm], check=True)
        screen_results[arm] = json.loads((OUT_DIR / f"{arm}_screen.json").read_text())

    # Pick winner: highest strict NoLiMa 8K, tie-break by lowest avg_expert_bits, then lowest KL_free
    def _rank_key(arm: str):
        r = screen_results[arm]
        return (
            r["retrieval_8k"]["nolima_strict_n"],
            -r["arm_meta"]["avg_expert_bits"],
            -r["heldout_kl"]["kl_free_vs_oq4e_fp32r"],
        )

    winner = max(screen_arms, key=_rank_key)
    print(f"\n=== Stage 3: Full N=50 MATH-500 Confirmation on Winner: {winner} ===", flush=True)
    subprocess.run([py, script, "--mode", "confirm", "--arm", winner], check=True)
    win_full = json.loads((OUT_DIR / f"{winner}_confirm.json").read_text())

    # Evaluate upfront KILL criteria cleanly
    strict_nl = win_full["retrieval_8k"]["nolima_strict_n"]
    mqar = win_full["retrieval_8k"]["breakdown"]["mqar_8192"]["mean_score"]
    math_n = win_full["math500_n50"]["n_correct"]
    cap_n = win_full["math500_n50"]["n_cap_hit"]
    mlx_act = win_full["mem_after_patch"]["mlx_active_gib"]
    swap_d = win_full["mem_end"]["swap_delta_mib"]
    dec_tps = win_full["clean_e2e_speed"]["decode_tok_s_med"]

    passed = (
        strict_nl >= 5
        and mqar >= 1.0
        and math_n >= 37
        and mlx_act <= 16.95
        and swap_d <= 0.1
    )
    verdict = "PROMOTE" if passed else "KILL"

    receipt = {
        "ticket": "fs-ujap",
        "experiment": "H1_multidomain_zipf_and_cold_floor",
        "verdict": verdict,
        "winner_arm": winner,
        "upfront_kill_gates": {
            "strict_nolima_8k_ge_5_of_6": {"value": f"{strict_nl}/6", "pass": strict_nl >= 5},
            "mqar_8k_eq_100pct": {"value": mqar, "pass": mqar >= 1.0},
            "math500_n50_ge_37_of_50": {"value": f"{math_n}/50 (cap={cap_n}/50)", "pass": math_n >= 37},
            "active_weight_gib_le_16_95": {"value": round(mlx_act, 3), "pass": mlx_act <= 16.95},
            "zero_swap_mib": {"value": round(swap_d, 2), "pass": swap_d <= 0.1},
            "decode_tok_s": dec_tps,
        },
        "calibration": json.loads((OUT_DIR / "calibration_summary.json").read_text()),
        "screen_summary": {
            a: {
                "avg_bits": r["arm_meta"]["avg_expert_bits"],
                "mlx_active_gib": r["mem_after_patch"]["mlx_active_gib"],
                "kl_free": r["heldout_kl"]["kl_free_vs_oq4e_fp32r"],
                "top1_agree": r["heldout_kl"]["top1_agree_vs_oq4e_fp32r"],
                "nolima_contains": f"{r['retrieval_8k']['nolima_contains_n']}/6",
                "nolima_strict": f"{r['retrieval_8k']['nolima_strict_n']}/6",
                "quote_leak_fp": r["retrieval_8k"]["nolima_quote_leak_fp"],
                "mqar": r["retrieval_8k"]["breakdown"]["mqar_8192"]["mean_score"],
                "decode_tok_s": r["clean_e2e_speed"]["decode_tok_s_med"],
                "prefill_256_tok_s": r["clean_e2e_speed"]["prefill_256_tok_s_med"],
                "peak_phys_gib": r["mem_end"]["peak_phys_footprint_gib"],
                "swap_delta_mib": r["mem_end"]["swap_delta_mib"],
            }
            for a, r in screen_results.items()
        },
        "winner_confirm": {
            "arm": winner,
            "avg_bits": win_full["arm_meta"]["avg_expert_bits"],
            "mlx_active_gib": win_full["mem_after_patch"]["mlx_active_gib"],
            "kl_free": win_full["heldout_kl"]["kl_free_vs_oq4e_fp32r"],
            "top1_agree": win_full["heldout_kl"]["top1_agree_vs_oq4e_fp32r"],
            "nolima_contains": f"{win_full['retrieval_8k']['nolima_contains_n']}/6",
            "nolima_strict": f"{win_full['retrieval_8k']['nolima_strict_n']}/6",
            "quote_leak_fp": win_full["retrieval_8k"]["nolima_quote_leak_fp"],
            "mqar": win_full["retrieval_8k"]["breakdown"]["mqar_8192"]["mean_score"],
            "math500_pass_at_1": f"{math_n}/50 ({win_full['math500_n50']['pass_at_1']*100:.1f}%)",
            "math500_levels": win_full["math500_n50"]["level_counts"],
            "math500_mean_tokens": win_full["math500_n50"]["mean_tokens"],
            "math500_cap_hit": f"{cap_n}/50",
            "decode_tok_s": dec_tps,
            "prefill_256_tok_s": win_full["clean_e2e_speed"]["prefill_256_tok_s_med"],
            "peak_phys_gib": win_full["mem_end"]["peak_phys_footprint_gib"],
            "swap_delta_mib": win_full["mem_end"]["swap_delta_mib"],
        },
    }
    (OUT_DIR / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print("\n=== FINAL H1 RECEIPT ===", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dry_check", "calibrate", "screen", "confirm", "all"], required=True)
    ap.add_argument("--arm", default="h1a_multi_320")
    args = ap.parse_args()
    if args.mode == "dry_check":
        run_dry_check()
    elif args.mode == "calibrate":
        run_calibrate()
    elif args.mode == "screen":
        run_screen_arm(args.arm, include_math50=False)
    elif args.mode == "confirm":
        run_screen_arm(args.arm, include_math50=True)
    elif args.mode == "all":
        run_all()


if __name__ == "__main__":
    main()
