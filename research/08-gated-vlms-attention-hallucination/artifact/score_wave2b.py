#!/usr/bin/env python3
"""Decoupled CPU OCR & KIE Scorer for Paper #8 Wave 2B (All 5 Suites).

Runs strictly on CPU in the evaluation environment (`fast_shared.outcome_eval`) on the
per-page JSONLs emitted by `extract_vlm_attention.py`, attaching exact canonical `gt_eval`
scores across all 5 Wave 2B suites:
  1. `puredocbench_en`: `evaluate_puredocbench`
  2. `olmocr_bench`:    `evaluate_olmocr_bench`
  3. `omnidocbench_en`: `evaluate_omnidocbench`
  4. `fintabnet_otsl`:  `evaluate_fintabnet_otsl` (with `teds`, `teds_s`, `grits_top`, `grits_con`, `numeric_cell_f1`)
  5. `cord_v2`:         BOTH `score_struct` (`evaluate_cord_v2`, grounded_field_f1 + ANLS) AND
                        `score_md` (plain-OCR receipt leaf-value fuzzy recall & normalized text sim)
                        with explicit `format` field so Wave 2B can audit both domain- and
                        format-confounded Simpson's paradox across all OCR models.

Canonical Paper #8 error rule (harmonized with Wave 1B, freeze_preregistration & evaluate_wave2b_blind):
  - `error_lt_85 = (primary_score < 0.85) or (not valid)`
  - `continuous_loss = 1.0 if (not valid) else clip(1.0 - primary_score, 0.0, 1.0)`
  - `error_score_only = (primary_score < 0.85)` recorded as diagnostic.

Supports splitting a single combined Wave 2B extraction JSONL directly into per-split scored
JSONLs (`fit`, `cal`, `blind`, `fit_clean`, `blind_clean`, `cord_v2`) so downstream
`freeze_preregistration.py` NEVER touches any `Blind` file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def _load_olmocr_tests(bench_root: Path, categories: set[str]) -> dict[str, list[dict[str, Any]]]:
    olm_dir = bench_root / "olmocr_bench" / "bench_data"
    by_id: dict[str, list[dict[str, Any]]] = {}
    for cat in sorted(categories):
        jl = olm_dir / f"{cat}.jsonl"
        if not jl.is_file():
            raise FileNotFoundError(f"Missing olmOCR jsonl: {jl}")
        with jl.open("r", encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():
                    continue
                row = json.loads(line)
                pdf_rel = str(row.get("pdf") or "").strip()
                if not pdf_rel:
                    continue
                oid = f"{cat}:{pdf_rel}"
                by_id.setdefault(oid, []).append(dict(row))
    return by_id


def _load_omnidoc_pages_by_img(bench_root: Path) -> dict[str, dict[str, Any]]:
    od_json = bench_root / "omnidocbench_en" / "OmniDocBench.json"
    if not od_json.is_file():
        raise FileNotFoundError(f"Missing OmniDocBench.json at {od_json}")
    raw = json.loads(od_json.read_text(encoding="utf-8"))
    by_img: dict[str, dict[str, Any]] = {}
    for page in raw:
        pinfo = page.get("page_info") or {}
        img_name = str(pinfo.get("image_path") or "").strip()
        if img_name and img_name not in by_img:
            by_img[img_name] = page
    return by_img


def _load_fintabnet_gold_html(bench_root: Path, needed_rows: Mapping[str, set[int]]) -> dict[tuple[str, int], str]:
    import pyarrow.parquet as pq
    from fast_shared.outcome_eval import reconstruct_fintabnet_html

    out: dict[tuple[str, int], str] = {}
    for rel, idxs in needed_rows.items():
        if not idxs:
            continue
        p = bench_root / "fintabnet_otsl" / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing FinTabNet parquet: {p}")
        sel = sorted(idxs)
        tbl = pq.read_table(p, columns=["html", "cells"]).take(sel)
        html_col = tbl.column("html").to_pylist()
        cells_col = tbl.column("cells").to_pylist()
        for r_idx, h_toks, cells in zip(sel, html_col, cells_col):
            out[(rel, int(r_idx))] = reconstruct_fintabnet_html(h_toks or [], cells or [])
    return out


def _load_cord_gt(bench_root: Path, needed_rows: Mapping[str, set[int]]) -> dict[tuple[str, int], dict[str, Any]]:
    import pyarrow.parquet as pq
    from fast_shared.outcome_eval import normalize_cord_v2_parse

    out: dict[tuple[str, int], dict[str, Any]] = {}
    for rel, idxs in needed_rows.items():
        if not idxs:
            continue
        p = bench_root / "cord_v2" / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing CORD-v2 parquet: {p}")
        sel = sorted(idxs)
        gt_col = pq.read_table(p, columns=["ground_truth"]).column("ground_truth").take(sel).to_pylist()
        for r_idx, raw_gt in zip(sel, gt_col):
            parsed = json.loads(raw_gt) if isinstance(raw_gt, str) else (raw_gt or {})
            gt_parse = parsed.get("gt_parse") if isinstance(parsed, Mapping) else {}
            norm = normalize_cord_v2_parse(gt_parse if isinstance(gt_parse, Mapping) else {})
            out[(rel, int(r_idx))] = norm
    return out


def _collect_cord_leaf_strings(obj: Any) -> list[str]:
    leaves: list[str] = []
    if isinstance(obj, Mapping):
        for v in obj.values():
            leaves.extend(_collect_cord_leaf_strings(v))
    elif isinstance(obj, list):
        for item in obj:
            leaves.extend(_collect_cord_leaf_strings(item))
    elif obj is not None:
        s = " ".join(str(obj).split()).strip()
        if s:
            leaves.append(s)
    return leaves


def _score_cord_markdown(pred: str, norm_gt: Mapping[str, Any], finish_reason: str) -> dict[str, Any]:
    from fast_shared.outcome_eval import fuzzy_find_substring, normalize_ocr_text
    from fast_shared.outcome_eval.ocr import content_repeat_rate, normalized_edit_distance

    rep = float(content_repeat_rate(pred or ""))
    md_valid = bool((pred or "").strip() and str(finish_reason) != "length" and rep < 0.15)
    leaves = _collect_cord_leaf_strings(norm_gt)
    pred_norm = normalize_ocr_text(pred or "", case_sensitive=False, strip_markdown=True)

    if not leaves:
        leaf_recall = 1.0 if md_valid else 0.0
        text_sim = 1.0 if md_valid else 0.0
    elif not pred_norm:
        leaf_recall = 0.0
        text_sim = 0.0
    else:
        sims: list[float] = []
        for lf in leaves:
            lf_norm = normalize_ocr_text(lf, case_sensitive=False, strip_markdown=True)
            if not lf_norm:
                continue
            _matched, best_dist, _end = fuzzy_find_substring(lf_norm, pred_norm, max_diffs=len(lf_norm))
            sims.append(max(0.0, 1.0 - float(best_dist) / float(max(1, len(lf_norm)))))
        leaf_recall = float(sum(sims) / max(1, len(sims))) if sims else 0.0
        gold_joined = normalize_ocr_text(" ".join(leaves), case_sensitive=False, strip_markdown=True)
        text_sim = max(0.0, 1.0 - float(normalized_edit_distance(pred_norm, gold_joined)))

    # Balanced receipt OCR score: leaf-value recall weighted equally with global text similarity
    score_md = 0.5 * leaf_recall + 0.5 * text_sim
    if not md_valid:
        score_md = 0.0
    return {
        "score_md": round(float(score_md), 6),
        "md_valid": bool(md_valid),
        "cord_leaf_recall": round(float(leaf_recall), 6),
        "cord_text_sim": round(float(text_sim), 6),
        "n_gt_leaves": len(leaves),
        "repeat_4gram": round(rep, 6),
    }


def _collect_manifest_by_id(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for key in ("fit", "cal", "blind", "fit_clean", "blind_clean", "cord_v2", "wave1b0_smoke", "wave1b_canary"):
        for rec in manifest.get(key) or []:
            iid = str(rec["item_id"])
            if iid not in by_id:
                by_id[iid] = dict(rec)
    return by_id


def score_wave2b_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    manifest: Mapping[str, Any],
    bench_root: Path,
    err_threshold: float = 0.85,
) -> list[dict[str, Any]]:
    from fast_shared.outcome_eval import (
        build_cord_v2_schema,
        evaluate_cord_v2,
        evaluate_fintabnet_otsl,
        evaluate_olmocr_bench,
        evaluate_omnidocbench,
        evaluate_puredocbench,
        omnidoc_layout_gold,
    )

    manifest_by_id = _collect_manifest_by_id(manifest)

    # Pre-index required datasets lazily based on suites present in rows
    suites_present = {str(r["suite"]) for r in rows}
    olm_cats = {
        str(manifest_by_id[str(r["item_id"])]["category"])
        for r in rows
        if str(r["suite"]) == "olmocr_bench"
    }
    olm_tests_map = _load_olmocr_tests(bench_root, olm_cats) if olm_cats else {}
    od_pages_map = _load_omnidoc_pages_by_img(bench_root) if "omnidocbench_en" in suites_present else {}

    ft_needed: dict[str, set[int]] = {}
    cord_needed: dict[str, set[int]] = {}
    for r in rows:
        mrec = manifest_by_id[str(r["item_id"])]
        su = str(r["suite"])
        if su == "fintabnet_otsl":
            ft_needed.setdefault(str(mrec["gt_rel"]), set()).add(int(mrec["row_idx"]))
        elif su == "cord_v2":
            cord_needed.setdefault(str(mrec["gt_rel"]), set()).add(int(mrec["row_idx"]))

    ft_gold_map = _load_fintabnet_gold_html(bench_root, ft_needed) if ft_needed else {}
    cord_gt_map = _load_cord_gt(bench_root, cord_needed) if cord_needed else {}
    cord_schema = build_cord_v2_schema() if cord_needed else {}
    pdb_gt_root = bench_root / "puredocbench_en" / "gt"

    scored_rows: list[dict[str, Any]] = []
    for row in rows:
        iid = str(row["item_id"])
        mrec = manifest_by_id[iid]
        suite = str(row["suite"])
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
                "error_score_only": bool(sc < err_threshold),
                "error_lt_85": bool((sc < err_threshold) or (not valid)),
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
                "error_score_only": bool(sc < err_threshold),
                "error_lt_85": bool((sc < err_threshold) or (not valid)),
                "error_lt_80": bool((sc < 0.80) or (not valid)),
                "n_tests": int(len(tests)),
                "n_passed": int(round(sc * len(tests))),
                "repeat_4gram": round(float(ev["repeat_4gram_rate"]), 6),
            }

        elif suite == "omnidocbench_en":
            page_json = od_pages_map[iid]
            gold = omnidoc_layout_gold(page_json)
            item = {
                "id": iid,
                "text_blocks": gold["text_blocks"],
                "tables": gold["tables"],
                "equations": gold["equations"],
                "optional_blocks": gold["optional_blocks"],
            }
            ev = evaluate_omnidocbench([item], [pred], finish_reasons=[fr], allow_html_tables=True)
            sc = float(ev["per_item_scores"][0])
            valid = bool(ev["per_item_valid"][0])
            gt_eval = {
                "primary_score": round(sc, 6),
                "continuous_loss": 1.0 if not valid else round(max(0.0, min(1.0, 1.0 - sc)), 6),
                "valid": valid,
                "error_score_only": bool(sc < err_threshold),
                "error_lt_85": bool((sc < err_threshold) or (not valid)),
                "error_lt_80": bool((sc < 0.80) or (not valid)),
                "text_ned": round(float(ev["text_edit_distance"]), 6),
                "reading_order_sim": round(float(ev["reading_order_sim"]), 6),
                "table_teds": round(float(ev["table_teds"]), 6) if ev.get("table_teds") is not None else None,
                "formula_sim": round(float(ev["formula_norm_sim"]), 6) if ev.get("formula_norm_sim") is not None else None,
                "repeat_4gram": round(float(ev["repeat_4gram_rate"]), 6),
            }

        elif suite == "fintabnet_otsl":
            gold_html = ft_gold_map[(str(mrec["gt_rel"]), int(mrec["row_idx"]))]
            item = {"id": iid, "gold_html": gold_html}
            ev = evaluate_fintabnet_otsl([item], [pred], finish_reasons=[fr], allow_html_tables=True)
            sc = float(ev["per_item_scores"][0])
            valid = bool(ev["per_item_valid"][0])
            gt_eval = {
                "primary_score": round(sc, 6),
                "continuous_loss": 1.0 if not valid else round(max(0.0, min(1.0, 1.0 - sc)), 6),
                "valid": valid,
                "error_score_only": bool(sc < err_threshold),
                "error_lt_85": bool((sc < err_threshold) or (not valid)),
                "error_lt_80": bool((sc < 0.80) or (not valid)),
                "teds": round(float(ev["teds"]), 6),
                "teds_s": round(float(ev["teds_s"]), 6),
                "grits_top": round(float(ev["grits_top"]), 6),
                "grits_con": round(float(ev["grits_con"]), 6),
                "numeric_cell_f1": round(float(ev["numeric_cell_f1"]), 6),
                "repeat_4gram": round(float(ev["repeat_4gram_rate"]), 6),
            }

        elif suite == "cord_v2":
            norm_gt = cord_gt_map[(str(mrec["gt_rel"]), int(mrec["row_idx"]))]
            ev_struct = evaluate_cord_v2(
                [{"id": iid, "gt_parse": norm_gt, "schema": cord_schema}],
                [pred],
                finish_reasons=[fr],
            )
            sc_struct = float(ev_struct["per_item_scores"][0]) if ev_struct.get("per_item_scores") else 0.0
            valid_struct = bool(ev_struct["per_item_valid"][0]) if ev_struct.get("per_item_valid") else False
            md_ev = _score_cord_markdown(pred, norm_gt, fr)
            sc_md = float(md_ev["score_md"])
            valid_md = bool(md_ev["md_valid"])
            # Primary score uses format-fair Markdown OCR score across all 6 OCR models, while
            # preserving exact JSON `score_struct` / `struct_valid` for format-confounded ablation.
            pred_format = "json" if valid_struct else "markdown_ocr"
            gt_eval = {
                "primary_score": round(sc_md, 6),
                "continuous_loss": 1.0 if not valid_md else round(max(0.0, min(1.0, 1.0 - sc_md)), 6),
                "valid": valid_md,
                "error_score_only": bool(sc_md < err_threshold),
                "error_lt_85": bool((sc_md < err_threshold) or (not valid_md)),
                "error_lt_80": bool((sc_md < 0.80) or (not valid_md)),
                "score_md": round(sc_md, 6),
                "md_valid": valid_md,
                "cord_leaf_recall": md_ev["cord_leaf_recall"],
                "cord_text_sim": md_ev["cord_text_sim"],
                "n_gt_leaves": md_ev["n_gt_leaves"],
                "score_struct": round(sc_struct, 6),
                "struct_valid": valid_struct,
                "anls": round(float(ev_struct.get("anls", 0.0)), 6),
                "format": pred_format,
                "repeat_4gram": md_ev["repeat_4gram"],
            }

        else:
            raise ValueError(f"Unsupported suite {suite!r}")

        out_row = {k: v for k, v in row.items() if k != "text"}
        out_row["split"] = str(mrec.get("split", row.get("split", "unknown")))
        out_row["doc_group_id"] = mrec.get("doc_group_id", row.get("doc_group_id"))
        out_row["text_chars"] = len(pred)
        out_row["gt_eval"] = gt_eval
        scored_rows.append(out_row)

    return scored_rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fout:
        for r in rows:
            fout.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Score Wave 2B JSONL outputs across all 5 OCR/KIE suites on CPU.")
    ap.add_argument("--manifest", required=True, help="Path to wave2b_panel_manifest.json")
    ap.add_argument("--in-jsonl", required=True, help="Input raw extraction JSONL")
    ap.add_argument("--out-jsonl", default=None, help="Optional combined scored output JSONL")
    ap.add_argument(
        "--out-split-dir",
        default=None,
        help="Optional directory to emit strictly separated per-split scored JSONLs (<model>_<split>.jsonl)",
    )
    ap.add_argument("--model-key", default=None, help="Model key prefix for --out-split-dir outputs")
    ap.add_argument("--bench-root", default=None, help="Outcome benchmarks cache root")
    args = ap.parse_args(argv)

    bench_root = (
        Path(args.bench_root).expanduser().resolve()
        if args.bench_root
        else (Path.home() / ".cache" / "fast-silicon" / "outcome-benchmarks")
    )
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    raw_rows = [json.loads(line) for line in Path(args.in_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = score_wave2b_rows(raw_rows, manifest=manifest, bench_root=bench_root)

    if args.out_jsonl:
        _write_jsonl(Path(args.out_jsonl), scored)

    split_counts: dict[str, int] = {}
    if args.out_split_dir:
        mk = args.model_key or (str(scored[0]["model_key"]) if scored else "model")
        sdir = Path(args.out_split_dir)
        by_split: dict[str, list[dict[str, Any]]] = {}
        for r in scored:
            by_split.setdefault(str(r["split"]), []).append(r)
        for sp, srows in sorted(by_split.items()):
            _write_jsonl(sdir / f"wave2b_{mk}_{sp}.jsonl", srows)
            split_counts[sp] = len(srows)

    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in scored:
        by_suite.setdefault(str(r["suite"]), []).append(r)

    summary = {
        "n_pages": len(scored),
        "split_counts": split_counts,
        "by_suite": {
            su: {
                "n": len(srows),
                "mean_raw_score": round(sum(float(x["gt_eval"]["primary_score"]) for x in srows) / max(1, len(srows)), 4),
                "mean_canonical_score": round(sum(1.0 - float(x["gt_eval"]["continuous_loss"]) for x in srows) / max(1, len(srows)), 4),
                "n_err_lt_85": sum(1 for x in srows if x["gt_eval"]["error_lt_85"]),
                "n_err_lt_85_score_only": sum(1 for x in srows if x["gt_eval"]["error_score_only"]),
                "n_invalid": sum(1 for x in srows if not x["gt_eval"]["valid"]),
            }
            for su, srows in sorted(by_suite.items())
        },
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
