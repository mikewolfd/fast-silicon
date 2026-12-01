"""Untruncated apples-to-apples GenRM vs Skywork preference benchmark on Arena and RB2 unseen."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import time
from typing import Any, Mapping, Sequence


def _default_qwen_model_dir() -> Path:
    revision = "4d4b423e71999777417dd587f429c9ad06e15dc0"
    return (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--mlx-community--Qwen3.5-4B-OptiQ-4bit"
        / "snapshots"
        / revision
    )


def _balanced_slice_tokens(tokens: Sequence[int], budget: int) -> list[int]:
    seq = list(tokens)
    if budget <= 0 or len(seq) <= budget:
        return seq[: max(0, budget)]
    if budget == 1:
        return seq[-1:]
    head_n = int(budget * 0.65)
    tail_n = budget - head_n
    if tail_n <= 0:
        return seq[:budget]
    return seq[:head_n] + seq[-tail_n:]


def prepare_bounded_item(
    tokenizer: Any,
    prompt: str,
    candidates: Sequence[str],
    *,
    system_prompt: str,
    verdict_suffix: str,
    max_prompt_chars: int = 16000,
    max_cand_chars: int = 16000,
    max_total_tokens: int = 4096,
) -> tuple[str, list[str], int, bool, bool]:
    """Ensure formatted chat prompt + verdict_suffix fits within ``max_total_tokens`` while preserving options."""
    from fast_decision_models.genrm import format_best_of_k_prompt, truncate_balanced

    raw_p = str(prompt or "").strip()
    raw_cands = [str(c or "").strip() for c in candidates]
    chars_truncated = len(raw_p) > max_prompt_chars or any(len(c) > max_cand_chars for c in raw_cands)

    p_cur = truncate_balanced(raw_p, max_prompt_chars)
    c_cur = [truncate_balanced(c, max_cand_chars) for c in raw_cands]
    suffix_ids = tokenizer.encode(verdict_suffix, add_special_tokens=False)

    def _tok_len(p_txt: str, c_list: Sequence[str]) -> int:
        body = format_best_of_k_prompt(
            p_txt,
            c_list,
            max_prompt_chars=max_prompt_chars,
            max_cand_chars=max_cand_chars,
        )
        ids = tokenizer.encode_chat(body, system_prompt=system_prompt, enable_thinking=False)
        return len(ids) + len(suffix_ids)

    n_tok = _tok_len(p_cur, c_cur)
    if n_tok <= max_total_tokens:
        return p_cur, c_cur, n_tok, chars_truncated, False

    # Token-level trim preserving candidates first (reserve >= 128 tokens for prompt).
    p_ids = tokenizer.encode(p_cur, add_special_tokens=False)
    c_ids_list = [tokenizer.encode(c, add_special_tokens=False) for c in c_cur]
    empty_tok = _tok_len("", ["" for _ in c_cur])
    content_budget = max(len(c_cur) + 16, max_total_tokens - empty_tok)
    min_prompt = min(len(p_ids), max(64, content_budget // 5))
    cand_pool = max(len(c_cur), content_budget - min_prompt)

    tot_c = sum(len(x) for x in c_ids_list)
    if tot_c > cand_pool:
        # Allocate equally up to each candidate's length, giving shorter candidates full coverage.
        rem = cand_pool
        alloc = [0] * len(c_ids_list)
        unresolved = list(range(len(c_ids_list)))
        while unresolved:
            share = max(1, rem // len(unresolved))
            progressed = False
            next_unres = []
            for idx in unresolved:
                ln = len(c_ids_list[idx])
                if ln <= share:
                    alloc[idx] = ln
                    rem -= ln
                    progressed = True
                else:
                    next_unres.append(idx)
            if not progressed:
                for pos, idx in enumerate(next_unres):
                    alloc[idx] = share + (1 if pos < (rem - share * len(next_unres)) else 0)
                break
            unresolved = next_unres
        c_kept = [_balanced_slice_tokens(ids, bud) for ids, bud in zip(c_ids_list, alloc, strict=True)]
    else:
        c_kept = c_ids_list

    c_trim = [tokenizer.decode(ids, skip_special_tokens=False) for ids in c_kept]
    prompt_budget = max(16, content_budget - sum(len(x) for x in c_kept))
    if len(p_ids) > prompt_budget:
        p_kept = _balanced_slice_tokens(p_ids, prompt_budget)
        p_trim = tokenizer.decode(p_kept, skip_special_tokens=False)
    else:
        p_kept = p_ids
        p_trim = p_cur

    n_tok = _tok_len(p_trim, c_trim)
    # Tight safety shrink if special tokens or BPE merges nudged total above max_total_tokens.
    while n_tok > max_total_tokens and (len(p_kept) > 32 or max(len(x) for x in c_kept) > 32):
        excess = n_tok - max_total_tokens + 4
        if len(p_kept) > 64:
            drop = min(len(p_kept) - 32, max(8, excess))
            p_kept = _balanced_slice_tokens(p_kept, len(p_kept) - drop)
            p_trim = tokenizer.decode(p_kept, skip_special_tokens=False)
        else:
            max_i = max(range(len(c_kept)), key=lambda idx: len(c_kept[idx]))
            drop = min(len(c_kept[max_i]) - 16, max(8, excess))
            c_kept[max_i] = _balanced_slice_tokens(c_kept[max_i], len(c_kept[max_i]) - drop)
            c_trim[max_i] = tokenizer.decode(c_kept[max_i], skip_special_tokens=False)
        n_tok = _tok_len(p_trim, c_trim)

    return p_trim, c_trim, n_tok, chars_truncated, True


def _cmd_score(args: argparse.Namespace) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import mlx.core as mx

    mx.set_memory_limit(18_500_000_000)
    mx.set_cache_limit(256 << 20)

    import fast_decision_models
    from fast_decision_models._common import acquire_hw_lock
    from fast_decision_models.genrm import BEST_OF_K_GENRM_SYSTEM, GenRMScorer
    import fast_qwen3
    from fast_shared.bench import get_unified_memory_footprint

    if args.assert_root is not None:
        exp = str(args.assert_root.resolve())
        for name, mod in (("fast_decision_models", fast_decision_models), ("fast_qwen3", fast_qwen3)):
            got = str(Path(mod.__file__).resolve())
            if not got.startswith(exp):
                raise AssertionError(f"{name}.__file__={got} does not live under {exp}")

    raw_bytes = args.inputs.read_bytes()
    rows = json.loads(raw_bytes)
    if args.smoke:
        longest = max(rows, key=lambda r: len(r["prompt"]) + sum(map(len, r["candidates"])))
        rows = [r for r in rows if r["id"] != longest["id"]][:7] + [longest]
    elif args.limit is not None:
        rows = rows[: int(args.limit)]

    size = len(rows[0]["candidates"])
    orders = [int(v) for v in args.orders.split(",")]
    labels = [chr(ord("A") + i) for i in range(size)]
    joined = "A or B" if size == 2 else ", ".join(labels[:-1]) + ", or " + labels[-1]
    verdict_suffix = f"Best option ({joined}):"

    ckpt_path = args.checkpoint or args.out.with_suffix(".checkpoint.jsonl")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    done_map: dict[tuple[str, int], dict[str, Any]] = {}
    if ckpt_path.is_file():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_map[(str(rec["id"]), int(rec["order"]))] = rec
        print(f"Resuming from {len(done_map)} checkpointed records in {ckpt_path}", flush=True)

    model_dir = args.model_dir or _default_qwen_model_dir()

    with acquire_hw_lock("eng5_untruncated_genrm"):
        t_load0 = time.perf_counter()
        with GenRMScorer(
            batch_size=args.batch_size,
            model_dir=model_dir,
            local_files_only=True,
            fp32_candidate_head=not args.bf16_head,
        ) as scorer:
            engine = scorer._get_engine()
            tok = engine.tokenizer
            load_sec = time.perf_counter() - t_load0
            mx.reset_peak_memory()
            started = time.perf_counter()
            prior_elapsed = 0.0

            with ckpt_path.open("a", encoding="utf-8") as ckpt_fp:
                for order in orders:
                    completed_this_order = 0
                    for idx, row in enumerate(rows):
                        ident = str(row["id"])
                        if (ident, order) in done_map:
                            completed_this_order += 1
                            prior_elapsed += float(done_map[(ident, order)].get("item_sec", 0.0))
                            continue

                        shifted_cands = list(row["candidates"][order:] + row["candidates"][:order])
                        p_bnd, c_bnd, n_tok, chars_tr, toks_tr = prepare_bounded_item(
                            tok,
                            row["prompt"],
                            shifted_cands,
                            system_prompt=BEST_OF_K_GENRM_SYSTEM,
                            verdict_suffix=verdict_suffix,
                            max_prompt_chars=args.max_prompt_chars,
                            max_cand_chars=args.max_cand_chars,
                            max_total_tokens=args.max_total_tokens,
                        )
                        t_item0 = time.perf_counter()
                        res = scorer.score_best_of_k(
                            [{"prompt": p_bnd, "candidates": c_bnd}],
                            max_prompt_chars=args.max_prompt_chars,
                            max_cand_chars=args.max_cand_chars,
                        )[0]
                        mx.clear_cache()
                        item_sec = time.perf_counter() - t_item0
                        unshifted_probs = [float(res.probs[(i - order) % size]) for i in range(size)]
                        rec = {
                            "id": ident,
                            "order": order,
                            "gold": row["gold_idx"],
                            "subset": row.get("subset"),
                            "scores": unshifted_probs,
                            "tokens": n_tok,
                            "chars_truncated": chars_tr,
                            "tokens_truncated": toks_tr,
                            "truncated": bool(chars_tr or toks_tr),
                            "item_sec": round(item_sec, 4),
                        }
                        done_map[(ident, order)] = rec
                        ckpt_fp.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        ckpt_fp.flush()
                        completed_this_order += 1
                        if completed_this_order % 100 == 0 or completed_this_order == len(rows):
                            fp = get_unified_memory_footprint()
                            print(
                                f"order={order} {completed_this_order}/{len(rows)} "
                                f"elapsed={time.perf_counter()-started:.1f}s "
                                f"rss_gb={fp['phys_footprint_gb']:.2f}",
                                flush=True,
                            )

            run_wall = time.perf_counter() - started
            peak_mlx_bytes = int(mx.get_peak_memory())
            end_mlx_bytes = int(mx.get_active_memory())
            mpp_stats = engine.model.mpp_linear_stats()
            proc_fp = get_unified_memory_footprint()

    items_out: list[dict[str, Any]] = []
    for row in rows:
        ident = str(row["id"])
        order_recs = [done_map[(ident, o)] for o in orders]
        avg_scores = [sum(rec["scores"][i] for rec in order_recs) / len(orders) for i in range(size)]
        pick = max(range(size), key=avg_scores.__getitem__)
        items_out.append(
            {
                "id": ident,
                "gold": row["gold_idx"],
                "subset": row.get("subset"),
                "orders": [{"order": r["order"], "scores": r["scores"], "tokens": r["tokens"]} for r in order_recs],
                "scores": avg_scores,
                "pick": pick,
                "tokens": max(r["tokens"] for r in order_recs),
                "chars_truncated": any(r["chars_truncated"] for r in order_recs),
                "tokens_truncated": any(r["tokens_truncated"] for r in order_recs),
                "truncated": any(r["truncated"] for r in order_recs),
                "item_sec_sum": round(sum(r.get("item_sec", 0.0) for r in order_recs), 4),
            }
        )

    report = {
        "n": len(rows),
        "inputs_sha256": sha256(raw_bytes).hexdigest(),
        "load_seconds": round(load_sec, 4),
        "seconds": round(run_wall + prior_elapsed, 4),
        "wall_seconds_this_proc": round(run_wall, 4),
        "mlx_peak_bytes": peak_mlx_bytes,
        "mlx_end_bytes": end_mlx_bytes,
        "process": proc_fp,
        "environment": {
            "mlx_version": str(mx.__version__),
            "macos": platform.mac_ver()[0],
            "chip_family": "M5",
            "batch_size": args.batch_size,
            "fp32_candidate_head": not args.bf16_head,
            "max_prompt_chars": args.max_prompt_chars,
            "max_cand_chars": args.max_cand_chars,
            "max_total_tokens": args.max_total_tokens,
            "orders": orders,
            "mpp": mpp_stats,
        },
        "truncation_summary": {
            "chars_truncated": sum(r["chars_truncated"] for r in items_out),
            "tokens_truncated": sum(r["tokens_truncated"] for r in items_out),
            "any_truncated": sum(r["truncated"] for r in items_out),
            "max_tokens": max(r["tokens"] for r in items_out),
        },
        "items": items_out,
    }
    args.out.write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")
    print(
        json.dumps(
            {
                "n": report["n"],
                "seconds": report["seconds"],
                "peak_mlx_gb": round(peak_mlx_bytes / (1024**3), 4),
                "peak_footprint_gb": round(float(proc_fp["peak_footprint_gb"]), 4),
                "truncation": report["truncation_summary"],
            }
        )
    )
    return 0


def _wilson95(hits: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 1.0]
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def _mcnemar(b_only: int, c_only: int) -> float:
    n = int(b_only) + int(c_only)
    if n <= 0:
        return 1.0
    k = min(int(b_only), int(c_only))
    lg_n1 = math.lgamma(n + 1)
    log_half_n = n * math.log(0.5)
    log_terms = [lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + log_half_n for j in range(k + 1)]
    max_lt = max(log_terms)
    tail = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def _compare_suite(
    sky_json: Path,
    gen_new_json: Path,
    gen_old_json: Path | None = None,
) -> dict[str, Any]:
    sky_doc = json.loads(sky_json.read_text(encoding="utf-8"))
    gen_doc = json.loads(gen_new_json.read_text(encoding="utf-8"))
    sky_map = {str(r["id"]): r for r in sky_doc["items"]}
    gen_map = {str(r["id"]): r for r in gen_doc["items"]}
    old_map = {str(r["id"]): r for r in json.loads(gen_old_json.read_text(encoding="utf-8"))["items"]} if gen_old_json else None

    ids = sorted(sky_map.keys() & gen_map.keys())
    if not ids:
        raise ValueError("No overlapping IDs between Skywork and GenRM outputs")

    def _stats(sub_ids: Sequence[str], *, by_subset: bool = False) -> dict[str, Any]:
        n = len(sub_ids)
        sh = gh = so = go = 0
        oh = 0
        sub_buckets: dict[str, list[str]] = {}
        for ident in sub_ids:
            sr, gr = sky_map[ident], gen_map[ident]
            s_ok = sr["pick"] == sr["gold"]
            g_ok = gr["pick"] == gr["gold"]
            sh += int(s_ok)
            gh += int(g_ok)
            if s_ok and not g_ok:
                so += 1
            elif g_ok and not s_ok:
                go += 1
            if old_map is not None:
                oh += int(old_map[ident]["pick"] == old_map[ident]["gold"])
            if by_subset and (sr.get("subset") or gr.get("subset")):
                sub_buckets.setdefault(str(sr.get("subset") or gr.get("subset")), []).append(ident)
        out: dict[str, Any] = {
            "n": n,
            "skywork_correct": sh,
            "skywork_acc": (sh / n) if n else None,
            "skywork_wilson95": _wilson95(sh, n) if n else None,
            "genrm_correct": gh,
            "genrm_acc": (gh / n) if n else None,
            "genrm_wilson95": _wilson95(gh, n) if n else None,
            "paired_diff_skywork_minus_genrm": ((sh - gh) / n) if n else None,
            "skywork_only": so,
            "genrm_only": go,
            "exact_mcnemar_p": _mcnemar(so, go),
        }
        if old_map is not None:
            out["old_cropped_genrm_correct"] = oh
            out["old_cropped_genrm_acc"] = (oh / n) if n else None
            out["genrm_gain_vs_old_cropped"] = ((gh - oh) / n) if n else None
        if by_subset and sub_buckets:
            out["by_subset"] = {k: _stats(v, by_subset=False) for k, v in sorted(sub_buckets.items())}
        return out

    # Slice by old-cropped vs old-untruncated (if old_map available) AND new truncated vs untruncated.
    new_untrunc = [i for i in ids if not gen_map[i].get("truncated") and not sky_map[i].get("truncated_candidates")]
    new_trunc = [i for i in ids if i not in set(new_untrunc)]
    res: dict[str, Any] = {
        "all_shared": _stats(ids, by_subset=True),
        "new_untruncated_intersection": _stats(new_untrunc, by_subset=True),
        "new_truncated_only": _stats(new_trunc, by_subset=True),
        "genrm_timing_sec": gen_doc.get("seconds"),
        "genrm_peak_mlx_gb": round(gen_doc["mlx_peak_bytes"] / (1024**3), 4) if gen_doc.get("mlx_peak_bytes") else None,
        "genrm_peak_footprint_gb": gen_doc.get("process", {}).get("peak_footprint_gb"),
        "genrm_truncation_summary": gen_doc.get("truncation_summary"),
        "skywork_timing_sec": sky_doc.get("seconds"),
        "skywork_peak_mlx_gb": round(sky_doc["mlx_peak_bytes"] / (1024**3), 4) if sky_doc.get("mlx_peak_bytes") else None,
        "skywork_peak_footprint_gb": sky_doc.get("process", {}).get("peak_footprint_gb"),
    }
    if old_map is not None:
        old_cropped = [i for i in ids if old_map[i].get("possibly_cropped")]
        old_uncropped = [i for i in ids if not old_map[i].get("possibly_cropped")]
        res["previously_cropped_slice"] = _stats(old_cropped, by_subset=True)
        res["previously_uncropped_slice"] = _stats(old_uncropped, by_subset=True)
    return res


def _cmd_analyze(args: argparse.Namespace) -> int:
    payload = {
        "arena": _compare_suite(args.arena_skywork, args.arena_genrm_new, args.arena_genrm_old),
        "rb2_unseen": _compare_suite(args.rb2_skywork, args.rb2_genrm_new, args.rb2_genrm_old),
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("score", help="Score Arena or RB2 unseen items with untruncated GenRM")
    ps.add_argument("--inputs", type=Path, required=True)
    ps.add_argument("--out", type=Path, required=True)
    ps.add_argument("--checkpoint", type=Path, default=None)
    ps.add_argument("--orders", required=True)
    ps.add_argument("--model-dir", type=Path, default=None)
    ps.add_argument("--assert-root", type=Path, default=None)
    ps.add_argument("--batch-size", type=int, default=1)
    ps.add_argument("--bf16-head", action="store_true")
    ps.add_argument("--max-prompt-chars", type=int, default=16000)
    ps.add_argument("--max-cand-chars", type=int, default=16000)
    ps.add_argument("--max-total-tokens", type=int, default=4096)
    ps.add_argument("--limit", type=int, default=None)
    ps.add_argument("--smoke", action="store_true")
    ps.set_defaults(func=_cmd_score)

    pa = sub.add_parser("analyze", help="Compute paired McNemar, Wilson 95%%, and truncation slice comparisons")
    pa.add_argument("--arena-skywork", type=Path, required=True)
    pa.add_argument("--arena-genrm-new", type=Path, required=True)
    pa.add_argument("--arena-genrm-old", type=Path, default=None)
    pa.add_argument("--rb2-skywork", type=Path, required=True)
    pa.add_argument("--rb2-genrm-new", type=Path, required=True)
    pa.add_argument("--rb2-genrm-old", type=Path, default=None)
    pa.add_argument("--output", type=Path, default=None)
    pa.set_defaults(func=_cmd_analyze)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
