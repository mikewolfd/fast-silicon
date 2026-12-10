#!/usr/bin/env python3
"""Decoupled CPU OCR scorer for Paper #8 Wave 1B Canary.

Runs in the CPU evaluation environment (`fast_shared.outcome_eval.ocr`) on the JSONL outputs
emitted by `extract_vlm_attention.py`, attaching exact `evaluate_puredocbench` and
`evaluate_olmocr_bench` scores to every page with zero GPU usage and zero user-path leaks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_olmocr_tests(bench_root: Path, categories: set[str]) -> dict[str, list[dict[str, Any]]]:
    olm_dir = bench_root / "olmocr_bench" / "bench_data"
    by_id: dict[str, list[dict[str, Any]]] = {}
    for cat in sorted(categories):
        jl = olm_dir / f"{cat}.jsonl"
        if not jl.is_file():
            raise FileNotFoundError(f"Missing olmOCR jsonl: {jl}")
        with jl.open("r", encoding="utf-8") as fp:
            for line in fp:
                row = json.loads(line)
                pdf_rel = str(row.get("pdf") or "").strip()
                if not pdf_rel:
                    continue
                oid = f"{cat}:{pdf_rel}"
                by_id.setdefault(oid, []).append(dict(row))
    return by_id


def score_model_jsonl(
    *,
    in_jsonl: Path,
    out_jsonl: Path,
    manifest: dict[str, Any],
    split: str,
    bench_root: Path,
) -> dict[str, Any]:
    from fast_shared.outcome_eval import (
        evaluate_olmocr_bench,
        evaluate_puredocbench,
        omnidoc_layout_gold,
    )

    manifest_by_id = {r["item_id"]: r for r in manifest[split]}
    olm_cats = {r["category"] for r in manifest[split] if r["suite"] == "olmocr_bench"}
    olm_tests_map = _load_olmocr_tests(bench_root, olm_cats) if olm_cats else {}
    pdb_gt_root = bench_root / "puredocbench_en" / "gt"

    rows = [json.loads(line) for line in in_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    scored_rows: list[dict[str, Any]] = []

    for row in rows:
        iid = row["item_id"]
        mrec = manifest_by_id[iid]
        suite = row["suite"]
        pred = str(row.get("text") or "")
        fr = str(row.get("finish_reason") or "stop")

        if suite == "puredocbench_en":
            gt_path = pdb_gt_root / str(mrec["gt_rel"])
            page_json = json.loads(gt_path.read_text(encoding="utf-8"))
            gold = omnidoc_layout_gold(page_json)
            item = {
                "id": iid,
                "domain": mrec["category"],
                "subcategory": mrec["subcategory"],
                "track": mrec["track"],
                "text_blocks": gold["text_blocks"],
                "tables": gold["tables"],
                "equations": gold["equations"],
                "optional_blocks": gold["optional_blocks"],
            }
            ev = evaluate_puredocbench([item], [pred], finish_reasons=[fr], allow_html_tables=True)
            sc = float(ev["per_item_scores"][0])
            valid = bool(ev["per_item_valid"][0])
            gt_eval: dict[str, Any] = {
                "primary_score": round(sc, 6),
                "continuous_loss": 1.0 if not valid else round(max(0.0, min(1.0, 1.0 - sc)), 6),
                "valid": valid,
                "error_score_only": bool(sc < 0.85),
                "error_lt_85": bool((sc < 0.85) or (not valid)),
                "error_lt_80": bool((sc < 0.80) or (not valid)),
                "text_ned": round(float(ev["text_edit_distance"]), 6),
                "reading_order_sim": round(float(ev["reading_order_sim"]), 6),
                "table_teds": round(float(ev["table_teds"]), 6) if ev.get("table_teds") is not None else None,
                "formula_sim": round(float(ev["formula_norm_sim"]), 6) if ev.get("formula_norm_sim") is not None else None,
                "repeat_4gram": round(float(ev["repeat_4gram_rate"]), 6),
            }
        elif suite == "olmocr_bench":
            tests = olm_tests_map.get(iid, [])
            item = {
                "id": iid,
                "category": mrec["category"],
                "pdf_rel": mrec["asset_rel"],
                "tests": tests,
            }
            ev = evaluate_olmocr_bench([item], [pred], finish_reasons=[fr], allow_html_tables=True)
            sc = float(ev["per_item_scores"][0])
            valid = bool(ev["per_item_valid"][0])
            gt_eval = {
                "primary_score": round(sc, 6),
                "continuous_loss": 1.0 if not valid else round(max(0.0, min(1.0, 1.0 - sc)), 6),
                "valid": valid,
                "error_score_only": bool(sc < 0.85),
                "error_lt_85": bool((sc < 0.85) or (not valid)),
                "error_lt_80": bool((sc < 0.80) or (not valid)),
                "n_tests": int(len(tests)),
                "n_passed": int(round(sc * len(tests))),
                "repeat_4gram": round(float(ev["repeat_4gram_rate"]), 6),
            }
        else:
            raise ValueError(f"Unsupported suite {suite!r}")

        # Keep scored artifact compact and path-free (store text_len + text_preview instead of raw full page dump if huge,
        # or keep clean fields with text_chars so receipts remain light and clean)
        out_row = {k: v for k, v in row.items() if k != "text"}
        out_row["text_chars"] = len(pred)
        out_row["gt_eval"] = gt_eval
        scored_rows.append(out_row)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for r in scored_rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    scores_all = [r["gt_eval"]["primary_score"] for r in scored_rows]
    scores_clean = [r["gt_eval"]["primary_score"] for r in scored_rows if r["track"] == "clean"]
    scores_real = [r["gt_eval"]["primary_score"] for r in scored_rows if r["track"] == "real"]
    scores_olm = [r["gt_eval"]["primary_score"] for r in scored_rows if r["suite"] == "olmocr_bench"]
    return {
        "n_pages": len(scored_rows),
        "mean_all": round(sum(scores_all) / max(1, len(scores_all)), 4),
        "mean_clean": round(sum(scores_clean) / max(1, len(scores_clean)), 4) if scores_clean else None,
        "mean_real": round(sum(scores_real) / max(1, len(scores_real)), 4) if scores_real else None,
        "mean_olmocr": round(sum(scores_olm) / max(1, len(scores_olm)), 4) if scores_olm else None,
        "n_err_lt_85_hard60": sum(
            1 for r in scored_rows if r["track"] in ("real", "hard_pdf") and r["gt_eval"]["error_lt_85"]
        ),
        "n_err_lt_85_score_only_hard60": sum(
            1 for r in scored_rows if r["track"] in ("real", "hard_pdf") and r["gt_eval"]["error_score_only"]
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Wave 1B Canary JSONL outputs on CPU.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="wave1b_canary")
    ap.add_argument("--bench-root", default=None)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()

    bench_root = (
        Path(args.bench_root).expanduser().resolve()
        if args.bench_root
        else (Path.home() / ".cache" / "fast-silicon" / "outcome-benchmarks")
    )
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    summary: dict[str, Any] = {}
    for mk in args.models:
        in_p = Path(args.in_dir) / f"canary_{mk}.jsonl"
        out_p = Path(args.out_dir) / f"wave1b_pages_{mk}.jsonl"
        summary[mk] = score_model_jsonl(
            in_jsonl=in_p,
            out_jsonl=out_p,
            manifest=manifest,
            split=args.split,
            bench_root=bench_root,
        )
        print(mk, json.dumps(summary[mk]), flush=True)


if __name__ == "__main__":
    main()
