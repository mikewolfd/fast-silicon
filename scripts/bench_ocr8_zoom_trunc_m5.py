"""Paired ABBA Base M5 evaluator for OCR-8: confidence-gated `zoom_recover='auto'` and `continue_on_truncation`."""

from __future__ import annotations

import argparse
import gc
import io
import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
from PIL import Image

from fast_ocr.ovis_engine import FastOvisOCREngine
from fast_ocr.preprocess import render_pdf_pages
from fast_shared.outcome_eval import (
    evaluate_fintabnet_otsl,
    evaluate_olmocr_bench,
    evaluate_omnidocbench,
    evaluate_us_gov_ocr,
    load_fintabnet_otsl,
    load_lockfile,
    load_olmocr_bench,
    load_omnidocbench_en,
    load_us_gov_ocr,
    resolve_cache_dir,
)


def _bytes_to_pil(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def _load_suite_items(
    suite: str,
    *,
    cache_dir: Path,
    lock: dict[str, Any],
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    if suite == "fintabnet_otsl":
        return load_fintabnet_otsl(
            tier="tier2",
            max_items=max_items,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=True,
        )
    if suite == "olmocr_bench":
        return load_olmocr_bench(
            tier="tier1",
            max_pages=max_items,
            download_pdfs=True,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=True,
        )
    if suite == "omnidocbench_en":
        return load_omnidocbench_en(
            tier="tier2",
            max_items=max_items,
            download_images=True,
            lock=lock,
            cache_dir=cache_dir,
            local_files_only=True,
        )
    if suite == "us_gov_ocr":
        return load_us_gov_ocr(
            max_items=max_items,
            cache_dir=cache_dir,
        )
    raise ValueError(f"Unsupported suite {suite!r}")


def _materialize_suite_images(suite: str, items: list[dict[str, Any]], *, dpi: int = 150) -> list[Image.Image]:
    imgs: list[Image.Image] = []
    for it in items:
        if suite == "fintabnet_otsl":
            imgs.append(_bytes_to_pil(it["image_bytes"]))
        elif suite == "omnidocbench_en":
            with Image.open(it["image_path"]) as im:
                imgs.append(im.convert("RGB"))
        elif it.get("pdf_path"):
            pidx = int(it.get("page_index", 0))
            pages = render_pdf_pages(it["pdf_path"], dpi=dpi, page_indices=[pidx], include_native_text=False)
            assert pages and pages[0].image is not None
            imgs.append(pages[0].image)
        else:
            with Image.open(it["image_path"]) as im:
                imgs.append(im.convert("RGB"))
    return imgs


def _evaluate_suite(
    suite: str,
    items: list[dict[str, Any]],
    preds: list[str],
    reasons: list[str],
) -> dict[str, Any]:
    if suite == "fintabnet_otsl":
        ev = evaluate_fintabnet_otsl(items, preds, finish_reasons=reasons, allow_html_tables=False)
        return {
            "primary": float(ev["numeric_cell_f1"]),
            "teds": float(ev["teds"]),
            "teds_s": float(ev["teds_s"]),
            "numeric_cell_f1": float(ev["numeric_cell_f1"]),
            "valid_rate": float(ev["valid_markdown_rate"]),
        }
    if suite == "olmocr_bench":
        ev = evaluate_olmocr_bench(items, preds, finish_reasons=reasons, allow_html_tables=False)
        per_cat = ev.get("per_category", {})
        ltt = per_cat.get("long_tiny_text", {})
        return {
            "primary": float(ev["overall_macro"]),
            "overall_macro": float(ev["overall_macro"]),
            "overall_no_hf": float(ev["overall_no_hf"]),
            "long_tiny_text": float(ltt.get("pass_rate", ltt.get("score", 0.0))) if isinstance(ltt, dict) else 0.0,
            "valid_rate": float(ev["valid_markdown_rate"]),
        }
    if suite == "omnidocbench_en":
        ev = evaluate_omnidocbench(items, preds, finish_reasons=reasons, allow_html_tables=False)
        tbl_teds = ev.get("table_teds")
        return {
            "primary": float(ev["omnidoc_overall"]),
            "omnidoc_overall": float(ev["omnidoc_overall"]),
            "table_teds": float(tbl_teds) if tbl_teds is not None else 0.0,
            "text_edit_distance": float(ev["text_edit_distance"]),
            "valid_rate": float(ev["valid_markdown_rate"]),
        }
    if suite == "us_gov_ocr":
        ev = evaluate_us_gov_ocr(items, preds, finish_reasons=reasons, allow_html_tables=False)
        tbl_teds = ev.get("table_teds")
        return {
            "primary": float(ev["us_gov_overall"]),
            "us_gov_overall": float(ev["us_gov_overall"]),
            "table_teds": float(tbl_teds) if tbl_teds is not None else 0.0,
            "text_edit_distance": float(ev.get("text_edit_distance", 0.0)),
            "valid_rate": float(ev["valid_markdown_rate"]),
        }
    raise ValueError(f"Unsupported suite {suite!r}")


def _run_arm_once(
    eng: FastOvisOCREngine,
    suite: str,
    items: list[dict[str, Any]],
    imgs: list[Image.Image],
    *,
    batch_size: int,
    zoom_recover: Any,
    continue_on_truncation: bool,
) -> dict[str, Any]:
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    t0 = time.perf_counter()
    outs = eng.ocr_images(
        imgs,
        batch_size=batch_size,
        zoom_recover=zoom_recover,
        continue_on_truncation=continue_on_truncation,
    )
    mx.synchronize()
    wall_s = time.perf_counter() - t0
    peak_gb = float(mx.get_peak_memory() / 1e9) if hasattr(mx, "get_peak_memory") else 0.0

    preds = [r.text for r in outs]
    reasons = [r.finish_reason for r in outs]
    metrics = _evaluate_suite(suite, items, preds, reasons)
    n_zoom_trig = sum(1 for r in outs if r.metadata.get("zoom_recovery", {}).get("triggered"))
    n_zoom_app = sum(1 for r in outs if r.metadata.get("zoom_recovery", {}).get("appended"))
    n_cont = sum(1 for r in outs if r.metadata.get("truncation_continuation", {}).get("applied"))
    n_len = sum(1 for r in outs if r.finish_reason == "length")
    return {
        "n_items": len(items),
        "wall_s": round(wall_s, 3),
        "peak_gb": round(peak_gb, 4),
        "zoom_triggered": n_zoom_trig,
        "zoom_appended": n_zoom_app,
        "cont_applied": n_cont,
        "finish_length": n_len,
        "metrics": metrics,
    }


def _evaluate_promotion_rule(summary: dict[str, Any], arm_name: str) -> dict[str, Any]:
    """Check OCR-8 promotion rule: >= +0.5 pp Numeric Cell F1 or olmOCR gain, 0 regressions, <= 3% E2E wall."""
    ftn = summary.get("fintabnet_otsl", {}).get("deltas", {}).get(arm_name, {})
    olm = summary.get("olmocr_bench", {}).get("deltas", {}).get(arm_name, {})
    omni = summary.get("omnidocbench_en", {}).get("deltas", {}).get(arm_name, {})

    num_f1_pp = float(ftn.get("numeric_cell_f1_pp", 0.0))
    olm_pp = float(olm.get("overall_macro_pp", 0.0))
    gain_met = (num_f1_pp >= 0.5) or (olm_pp >= 0.5)

    regressions: list[str] = []
    if float(ftn.get("teds_pp", 0.0)) < -0.1 or num_f1_pp < -0.1:
        regressions.append("fintabnet_otsl")
    if olm_pp < -0.1:
        regressions.append("olmocr_bench")
    if float(omni.get("omnidoc_overall_pp", 0.0)) < -0.1:
        regressions.append("omnidocbench_en")

    wall_deltas = [
        float(suite_rec.get("deltas", {}).get(arm_name, {}).get("wall_pct", 0.0))
        for suite_rec in summary.values()
        if isinstance(suite_rec, dict) and arm_name in suite_rec.get("deltas", {})
    ]
    max_wall_pct = max(wall_deltas, default=0.0)
    wall_ok = max_wall_pct <= 3.0
    promote = bool(gain_met and not regressions and wall_ok)
    return {
        "promote_to_default": promote,
        "gain_met": gain_met,
        "num_f1_pp": round(num_f1_pp, 3),
        "olmocr_pp": round(olm_pp, 3),
        "regressions": regressions,
        "max_wall_pct": round(max_wall_pct, 2),
        "wall_ok": wall_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OCR-8 Base M5 paired ABBA evaluation for zoom_recover='auto' and continue_on_truncation.")
    parser.add_argument(
        "--suites",
        default="fintabnet_otsl,us_gov_ocr,olmocr_bench,omnidocbench_en",
        help="Comma-separated suites to evaluate.",
    )
    parser.add_argument("--arms", default="base,zoom_auto,cont_trunc", help="Comma-separated arms (base,zoom_auto,cont_trunc,both).")
    parser.add_argument("--rounds", type=int, default=1, help="ABBA rounds (1=A-B-B-A single pair per arm, 2=two pairs).")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-items", type=int, default=None, help="Optional per-suite item cap for smoke tests.")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--out", default="artifacts/ocr8_m5_abba.json")
    args = parser.parse_args(argv)

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_cfg: dict[str, tuple[Any, bool]] = {
        "base": (False, False),
        "zoom_auto": ("auto", False),
        "cont_trunc": (False, True),
        "both": ("auto", True),
    }

    cache_dir = resolve_cache_dir()
    lock, _ = load_lockfile()
    eng = FastOvisOCREngine(
        model_path=args.model_path,
        max_tokens=int(args.max_tokens),
        zoom_recover=False,
        continue_on_truncation=False,
        collect_logprob_confidence="auto",
    )

    out_report: dict[str, Any] = {"suites": {}, "promotion": {}}
    try:
        # Untimed tiny warmup so weight loading and Metal compilation stay outside arm 1 wall time.
        tiny = Image.new("RGB", (64, 64), (255, 255, 255))
        _ = eng.ocr_image(
            tiny,
            output_format="raw",
            crop_margins=False,
            auto_orient=False,
            speculative="off",
            max_tokens=2,
        )
        mx.synchronize()
        for suite in suites:
            try:
                items = _load_suite_items(suite, cache_dir=cache_dir, lock=lock, max_items=args.max_items)
            except FileNotFoundError as exc:
                print(f"[ocr8] skipping {suite}: {exc}")
                continue
            if not items:
                continue
            bs = 16 if suite == "fintabnet_otsl" else 8
            imgs = _materialize_suite_images(suite, items)
            print(f"[ocr8] running {suite} (n={len(items)}, bs={bs}) arms={arms}")

            # Paired ABBA order: forward then reverse per round
            order: list[str] = []
            for _ in range(max(1, int(args.rounds))):
                order.extend(arms)
                order.extend(reversed(arms))

            runs_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
            for arm in order:
                zr, ct = arm_cfg[arm]
                rec = _run_arm_once(
                    eng,
                    suite,
                    items,
                    imgs,
                    batch_size=bs,
                    zoom_recover=zr,
                    continue_on_truncation=ct,
                )
                runs_by_arm[arm].append(rec)
                print(
                    f"  [{suite}][{arm}] wall={rec['wall_s']:.2f}s ram={rec['peak_gb']:.3f}GB "
                    f"zoom={rec['zoom_triggered']}/{rec['zoom_appended']} cont={rec['cont_applied']} "
                    f"metrics={rec['metrics']}"
                )

            agg: dict[str, Any] = {}
            for arm, recs in runs_by_arm.items():
                mean_wall = sum(r["wall_s"] for r in recs) / len(recs)
                max_ram = max(r["peak_gb"] for r in recs)
                agg[arm] = {
                    "n_runs": len(recs),
                    "mean_wall_s": round(mean_wall, 3),
                    "peak_gb": round(max_ram, 4),
                    "zoom_triggered": recs[0]["zoom_triggered"],
                    "zoom_appended": recs[0]["zoom_appended"],
                    "cont_applied": recs[0]["cont_applied"],
                    "finish_length": recs[0]["finish_length"],
                    "metrics": recs[0]["metrics"],
                    "runs": recs,
                }

            deltas: dict[str, Any] = {}
            if "base" in agg:
                b_wall = max(1e-6, float(agg["base"]["mean_wall_s"]))
                b_m = agg["base"]["metrics"]
                for arm in arms:
                    if arm == "base":
                        continue
                    a_m = agg[arm]["metrics"]
                    d_rec: dict[str, float] = {
                        "wall_pct": round(100.0 * (float(agg[arm]["mean_wall_s"]) - b_wall) / b_wall, 3),
                        "peak_gb_delta": round(float(agg[arm]["peak_gb"]) - float(agg["base"]["peak_gb"]), 4),
                    }
                    for mk, mv in a_m.items():
                        if mk in b_m:
                            d_rec[f"{mk}_pp"] = round(100.0 * (float(mv) - float(b_m[mk])), 3)
                    deltas[arm] = d_rec

            out_report["suites"][suite] = {"n_items": len(items), "arms": agg, "deltas": deltas}
            del imgs
            gc.collect()
    finally:
        eng.close()

    for arm in arms:
        if arm != "base":
            out_report["promotion"][arm] = _evaluate_promotion_rule(out_report["suites"], arm)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(f"[ocr8] wrote {out_path}")
    print(json.dumps(out_report["promotion"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
