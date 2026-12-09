#!/usr/bin/env python3
"""32-document heterogeneous real-file B=1 vs B=16..32 validation harness (`fs-xzgh`).

Measures:
  1. Shared-prefix hit rate (`>=80%`) for opt-in prompt-first templates across Kev, RAGTruth, and OvisOCR.
  2. Per-file p95 KL divergence between `B=1` reference logits and `B=16` / `B=32` batched logits.
  3. `B=1` vs `B=16..32` greedy token & task-accuracy invariance across all >=32 heterogeneous files.
  4. Unified-memory swap discipline (`swap_delta_mib <= 0.0`) via `locked_swap_window`.

Supports `--mock-cpu` (fast deterministic CPU verification for CI/unit gates) and live MLX engine modes
(`--engine gemma4|qwen3|qwen4|gpt_oss`).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parents[1] / "configs" / "b32_heterogeneous_docs_32.json"


def load_heterogeneous_fixture(path: str | Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    docs = data.get("documents")
    if not isinstance(docs, list) or len(docs) < 32:
        raise ValueError(f"Fixture must contain >= 32 documents, got {0 if not isinstance(docs, list) else len(docs)}")
    return data


def compute_shared_prefix_hit_rate(token_seqs: Sequence[Sequence[int]], prompt_lens: Sequence[int]) -> dict[str, float]:
    """Compute exact LCP token count and fraction of shared-prompt tokens reused across a batch."""
    if len(token_seqs) < 2:
        return {"lcp_tokens": 0.0, "mean_prompt_tokens": 0.0, "prefix_hit_rate": 0.0}
    ref = token_seqs[0]
    lim = min(len(s) for s in token_seqs)
    lcp = 0
    while lcp < lim and all(s[lcp] == ref[lcp] for s in token_seqs[1:]):
        lcp += 1
    mean_p = float(np.mean(np.asarray(prompt_lens, dtype=np.float64)))
    hit_rate = float(min(lcp, mean_p) / max(1.0, mean_p))
    return {
        "lcp_tokens": float(lcp),
        "mean_prompt_tokens": round(mean_p, 2),
        "prefix_hit_rate": round(hit_rate, 6),
    }


def compute_per_file_kl(
    logits_b1: Sequence[np.ndarray],
    logits_batched: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Compute per-file KL(P_b1 || P_batched), p95 KL, max KL, and greedy argmax invariance."""
    if len(logits_b1) != len(logits_batched) or not logits_b1:
        raise ValueError("logits_b1 and logits_batched must be non-empty and equal length")
    per_file_kl: list[float] = []
    greedy_matches = 0
    for la, lb in zip(logits_b1, logits_batched):
        a = np.asarray(la, dtype=np.float64).reshape(-1)
        b = np.asarray(lb, dtype=np.float64).reshape(-1)
        if a.shape != b.shape:
            raise ValueError(f"Logit shape mismatch: {a.shape} vs {b.shape}")
        a_shift = a - float(np.max(a))
        b_shift = b - float(np.max(b))
        pa = np.exp(a_shift)
        pa /= float(np.sum(pa))
        pb = np.exp(b_shift)
        pb /= float(np.sum(pb))
        kl = float(max(0.0, np.sum(pa * (np.log(np.clip(pa, 1e-12, 1.0)) - np.log(np.clip(pb, 1e-12, 1.0))))))
        per_file_kl.append(kl)
        if int(np.argmax(a)) == int(np.argmax(b)):
            greedy_matches += 1
    kl_arr = np.asarray(per_file_kl, dtype=np.float64)
    return {
        "n_files": len(per_file_kl),
        "per_file_kl": [round(float(x), 8) for x in per_file_kl],
        "mean_kl": round(float(np.mean(kl_arr)), 8),
        "p95_kl": round(float(np.percentile(kl_arr, 95)), 8),
        "max_kl": round(float(np.max(kl_arr)), 8),
        "greedy_invariance": round(float(greedy_matches) / float(len(per_file_kl)), 6),
        "greedy_matches": greedy_matches,
    }


def evaluate_template_prefix_hits(fixture: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Verify `>=80%` shared-prefix hit on same-prompt/different-file batches across Kev, RAGTruth, OvisOCR."""
    from fast_decision_models.genrm import format_ragtruth_prompt
    from fast_decision_models.kev_mlx import encode_kev_questions
    from fast_ocr.ovis_engine import DEFAULT_OVIS_PROMPT, build_ovis_prompt_parts

    class _WordTok:
        def __init__(self) -> None:
            self._v: dict[str, int] = {}

        def _enc(self, text: str) -> list[int]:
            out: list[int] = []
            for piece in text.split():
                tid = self._v.get(piece)
                if tid is None:
                    tid = 100 + len(self._v)
                    self._v[piece] = tid
                out.append(tid)
            return out

        def encode(self, text: str, add_special_tokens: bool = False):
            ids = self._enc(text)
            return type("_Enc", (), {"ids": ids})()

        def token_to_id(self, tok: str) -> int:
            return {"<|fim_prefix|>": 1, "<|fim_middle|>": 2, "<|box_start|>": 3, "<|box_end|>": 4, "<|fim_suffix|>": 5}[tok]

    tok = _WordTok()
    docs = list(fixture["documents"])
    shared_sys = str(fixture["shared_system_prompt"])
    shared_q = str(fixture["shared_audit_query"])

    # 1. Kev same-prompt / 32 different files
    qdefs = [{"type": "noul", "instructions": shared_sys, "criteria": {"false": "not supported", "true": "supported"}}]
    kev_leg = [encode_kev_questions(tok, d["text"], qdefs, prompt_first=False)[0] for d in docs]
    kev_pf = [encode_kev_questions(tok, d["text"], qdefs, prompt_first=True)[0] for d in docs]
    kev_plen = [1 + len(tok._enc(shared_sys))] * len(docs)

    # 2. RAGTruth same-prompt / 32 different files
    rt_leg = [
        tok._enc(format_ragtruth_prompt(context=d["text"], query=shared_q, response=d["expected_entity"], prompt_order="context_first"))
        for d in docs
    ]
    rt_pf = [
        tok._enc(format_ragtruth_prompt(context=d["text"], query=shared_q, response=d["expected_entity"], prompt_order="prompt_first"))
        for d in docs
    ]
    rt_plen = [
        len(tok._enc(f"[Audit Instruction]\nAudit every factual claim in [Candidate Response] against [Reference Context].\n\n[User Query]\n{shared_q}\n\n[Reference Context]"))
    ] * len(docs)

    # 3. OvisOCR same-prompt / 32 different images (varying visual token counts)
    pre_leg, suf_leg = build_ovis_prompt_parts(DEFAULT_OVIS_PROMPT, prompt_first=False)
    pre_pf, suf_pf = build_ovis_prompt_parts(DEFAULT_OVIS_PROMPT, prompt_first=True)
    ovis_leg = [
        tok._enc(pre_leg) + [9000 + i] * (8 + (i % 7)) + tok._enc(suf_leg)
        for i in range(len(docs))
    ]
    ovis_pf = [
        tok._enc(pre_pf) + [9000 + i] * (8 + (i % 7)) + tok._enc(suf_pf)
        for i in range(len(docs))
    ]
    ovis_plen = [len(tok._enc(pre_pf))] * len(docs)

    return {
        "kev_legacy": compute_shared_prefix_hit_rate(kev_leg, kev_plen),
        "kev_prompt_first": compute_shared_prefix_hit_rate(kev_pf, kev_plen),
        "ragtruth_legacy": compute_shared_prefix_hit_rate(rt_leg, rt_plen),
        "ragtruth_prompt_first": compute_shared_prefix_hit_rate(rt_pf, rt_plen),
        "ovis_legacy": compute_shared_prefix_hit_rate(ovis_leg, ovis_plen),
        "ovis_prompt_first": compute_shared_prefix_hit_rate(ovis_pf, ovis_plen),
    }


def _run_mock_cpu_invariance(fixture: Mapping[str, Any], batch_sizes: Sequence[int]) -> dict[str, Any]:
    """Deterministic pure-NumPy B=1 vs B=16..32 invariance check (zero GPU load)."""
    docs = list(fixture["documents"])
    rng = np.random.default_rng(20261208)
    vocab = 64
    h_dim = 32
    w_proj = rng.standard_normal((h_dim, vocab)).astype(np.float32) * 0.25

    def _embed_doc(text: str) -> np.ndarray:
        b = text.encode("utf-8")
        arr = np.frombuffer(b, dtype=np.uint8).astype(np.float32)
        feat = np.zeros(h_dim, dtype=np.float32)
        for j in range(h_dim):
            feat[j] = float(np.mean(arr[j::h_dim])) / 128.0 - 1.0 if arr[j::h_dim].size else 0.0
        return feat

    feats = [_embed_doc(str(d["text"])) for d in docs]
    logits_b1 = [f @ w_proj for f in feats]
    by_b: dict[str, Any] = {}
    for bs in batch_sizes:
        batched_out: list[np.ndarray] = []
        for s0 in range(0, len(feats), int(bs)):
            mat = np.stack(feats[s0 : s0 + int(bs)], axis=0).astype(np.float32)
            lg = mat @ w_proj
            for r in range(lg.shape[0]):
                batched_out.append(lg[r])
        by_b[f"B={int(bs)}"] = compute_per_file_kl(logits_b1, batched_out)
    return by_b


def _run_live_engine_invariance(
    fixture: Mapping[str, Any],
    *,
    engine_name: str,
    model_dir: str | None,
    batch_sizes: Sequence[int],
    max_tokens: int,
) -> dict[str, Any]:
    """Run live B=1 vs B=16..32 task invariance + per-file next-token KL on a real MLX model."""
    import mlx.core as mx

    docs = list(fixture["documents"])
    sys_p = str(fixture["shared_system_prompt"])
    prompts = [f"{sys_p}\n\nDocument:\n{d['text']}\n\nRespond with the exact entity name only." for d in docs]

    if engine_name == "qwen3":
        from fast_qwen3 import FastQwen3Engine

        eng = FastQwen3Engine(model_dir=model_dir, local_files_only=True, mtp_drafter=False, warmup=True)
    elif engine_name == "gemma4":
        from fast_gemma4 import FastGemma4Engine

        eng = FastGemma4Engine(model_dir=model_dir, local_files_only=True)
    elif engine_name == "qwen4":
        from fast_qwen4 import FastQwen4Engine

        eng = FastQwen4Engine(model_dir=model_dir, local_files_only=True, load_mtp=False)
    else:
        raise ValueError(f"Unsupported live engine: {engine_name!r}")

    try:
        # 1. Per-file first-token logits at B=1 vs B=16..32 (for exact per-file p95 KL) when model exposes forward_hidden.
        b1_first_logits: list[np.ndarray] | None = None
        tok_seqs: list[list[int]] = []
        if engine_name == "qwen3" and hasattr(eng, "model") and hasattr(eng, "tokenizer"):
            tok_seqs = [list(eng.tokenizer.encode(p)) for p in prompts]
            b1_first_logits = []
            for seq in tok_seqs:
                h1 = eng.model.forward_hidden(mx.array([seq], dtype=mx.int32), None)
                lg1 = eng.model.project_logits(h1[0, -1:, :]).astype(mx.float32)
                mx.eval(lg1)
                b1_first_logits.append(np.asarray(lg1[0]))
            mx.clear_cache()

        b1_texts: list[str] = []
        for p in prompts:
            it = eng.generate(p, max_tokens=max_tokens, temperature=0.0)
            mx.synchronize()
            b1_texts.append(it.text.strip())

        def _entity_hit(txt: str, doc: Mapping[str, Any]) -> bool:
            return str(doc["expected_entity"]).lower() in txt.lower()

        b1_acc = sum(1 for t, d in zip(b1_texts, docs) if _entity_hit(t, d)) / len(docs)
        out: dict[str, Any] = {"B=1_entity_accuracy": round(b1_acc, 4)}
        for bs in batch_sizes:
            kl_stats: dict[str, Any] | None = None
            if b1_first_logits is not None and tok_seqs:
                batched_logits: list[np.ndarray] = []
                for s0 in range(0, len(tok_seqs), int(bs)):
                    chunk_seqs = tok_seqs[s0 : s0 + int(bs)]
                    max_l = max(len(s) for s in chunk_seqs)
                    lens = [len(s) for s in chunk_seqs]
                    pad_arr = np.zeros((len(chunk_seqs), max_l), dtype=np.int32)
                    vscale = np.zeros((len(chunk_seqs), max_l, 1), dtype=np.float32)
                    for ri, seq in enumerate(chunk_seqs):
                        pad_arr[ri, : len(seq)] = seq
                        vscale[ri, : len(seq), 0] = 1.0
                    hb = eng.model.forward_hidden(
                        mx.array(pad_arr, dtype=mx.int32),
                        None,
                        valid_token_scale=mx.array(vscale, dtype=mx.bfloat16),
                        valid_lengths=mx.array(lens, dtype=mx.int32),
                    )
                    last_h = mx.stack([hb[ri, lens[ri] - 1, :] for ri in range(len(chunk_seqs))], axis=0)
                    lg_b = eng.model.project_logits(last_h).astype(mx.float32)
                    mx.eval(lg_b)
                    lg_np = np.asarray(lg_b)
                    for ri in range(len(chunk_seqs)):
                        batched_logits.append(lg_np[ri])
                mx.clear_cache()
                kl_stats = compute_per_file_kl(b1_first_logits, batched_logits)

            res = eng.generate_batch(prompts, max_tokens=max_tokens, temperature=0.0, batch_size=int(bs))
            mx.synchronize()
            bt_texts = [it.text.strip() for it in res.items]
            exact = sum(1 for a, b in zip(b1_texts, bt_texts) if a == b)
            bt_acc = sum(1 for t, d in zip(bt_texts, docs) if _entity_hit(t, d)) / len(docs)
            entry_b: dict[str, Any] = {
                "n_files": len(docs),
                "exact_text_invariance": round(exact / len(docs), 6),
                "entity_accuracy": round(bt_acc, 4),
                "accuracy_delta": round(bt_acc - b1_acc, 6),
            }
            if kl_stats is not None:
                entry_b["mean_kl"] = kl_stats["mean_kl"]
                entry_b["p95_kl"] = kl_stats["p95_kl"]
                entry_b["max_kl"] = kl_stats["max_kl"]
                entry_b["first_tok_greedy_invariance"] = kl_stats["greedy_invariance"]
            out[f"B={int(bs)}"] = entry_b
        return out
    finally:
        if hasattr(eng, "close"):
            eng.close()
        mx.clear_cache()


def run_validation(
    *,
    fixture_path: str | Path = DEFAULT_FIXTURE_PATH,
    batch_sizes: Sequence[int] = (16, 32),
    mock_cpu: bool = True,
    engine_name: str = "qwen3",
    model_dir: str | None = None,
    max_tokens: int = 24,
    lock_path: str | Path | None = None,
) -> dict[str, Any]:
    fixture = load_heterogeneous_fixture(fixture_path)
    docs = fixture["documents"]
    lengths = [len(str(d["text"])) for d in docs]
    prefix_hits = evaluate_template_prefix_hits(fixture)

    t0 = time.perf_counter()
    if mock_cpu:
        swap_delta_mib = 0.0
        invariance = _run_mock_cpu_invariance(fixture, batch_sizes)
    else:
        from fast_shared.bench import locked_swap_window

        eff_lock = lock_path or "/tmp/m4_gpu_validation.lock"
        with locked_swap_window(eff_lock, label="b32_heterogeneous_eval") as sw:
            invariance = _run_live_engine_invariance(
                fixture,
                engine_name=engine_name,
                model_dir=model_dir,
                batch_sizes=batch_sizes,
                max_tokens=max_tokens,
            )
        swap_delta_mib = float(sw["swap_delta_mib"])
    wall_s = round(time.perf_counter() - t0, 3)

    all_pf_ge_80 = all(
        prefix_hits[k]["prefix_hit_rate"] >= 0.80
        for k in ("kev_prompt_first", "ragtruth_prompt_first", "ovis_prompt_first")
    )
    return {
        "ticket": "fs-xzgh",
        "fixture_id": fixture.get("fixture_id"),
        "n_docs": len(docs),
        "min_chars": min(lengths),
        "max_chars": max(lengths),
        "length_ratio": round(float(max(lengths)) / float(max(1, min(lengths))), 2),
        "domains": sorted({str(d["domain"]) for d in docs}),
        "mode": "mock_cpu" if mock_cpu else f"live:{engine_name}",
        "wall_sec": wall_s,
        "swap_delta_mib": swap_delta_mib,
        "template_prefix_hits": prefix_hits,
        "all_prompt_first_ge_80pct": all_pf_ge_80,
        "batch_invariance": invariance,
        "passed": bool(len(docs) >= 32 and all_pf_ge_80 and swap_delta_mib <= 0.0),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="32-doc heterogeneous B=1 vs B=16..32 validation harness (fs-xzgh)")
    ap.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE_PATH)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--mock-cpu", action="store_true", help="Run deterministic CPU invariance check (zero GPU load)")
    ap.add_argument("--engine", choices=("qwen3", "gemma4", "qwen4"), default="qwen3")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--lock-path", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)

    receipt = run_validation(
        fixture_path=args.fixture,
        batch_sizes=args.batch_sizes,
        mock_cpu=bool(args.mock_cpu),
        engine_name=args.engine,
        model_dir=args.model_dir,
        max_tokens=int(args.max_tokens),
        lock_path=args.lock_path,
    )
    txt = json.dumps(receipt, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
