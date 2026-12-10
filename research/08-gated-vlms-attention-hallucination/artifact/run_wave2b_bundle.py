#!/usr/bin/env python3
"""Tracked Deterministic Bundle Driver & Read-Only Replay Auditor for Paper #8 Wave 2B.

Supports three modes (zero hardcoded paths; defaults resolve relative to this file):
  --freeze    Replay Fit+Cal pre-registration across all 6 models (NEVER passes Blind rows)
              into a `paper08_wave2b_preregistration_bundle_v2` JSON.
  --evaluate  Replay single-shot Blind evaluation directly from a committed
              `paper08_wave2b_preregistration_bundle_v2` JSON (`strict_hash=True`) +
              the 6 `wave2b_pages_*.jsonl` files into a unified summary JSON.
  --check     Read-only end-to-end audit (writes ZERO files to disk):
                1. Verifies Commit A `wave2b_preregistration_frozen.json` `bundle_sha256`
                   and all 6 inner `preregistration_sha256` digests under `strict_hash=True`.
                2. Replays Fit+Cal freezing and asserts 0 mismatches on all weights,
                   thresholds, and Fit/Cal summaries vs committed Commit A receipt.
                3. Verifies Commit B `wave2b_blind_summary.json` `summary_sha256`, replays
                   single-shot Blind evaluation (`n_boot=10000, seed=20261209, strict_hash=True`)
                   + cross-model OCR & sink anatomy summaries directly from the 6 scored
                   `wave2b_pages_*.jsonl` files, and asserts 0 mismatches on every committed
                   field (also reporting the additive `canonical_score` clean->real shift).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import mannwhitneyu

ARTIFACT_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = ARTIFACT_DIR / "receipts"
if str(ARTIFACT_DIR) not in sys.path:
    sys.path.insert(0, str(ARTIFACT_DIR))

import evaluate_wave2b_blind as eb
import freeze_preregistration as fp


LADDER_SPEC: tuple[tuple[str, bool], ...] = (
    ("U1_lightonocr2", False),
    ("U2_glm_ocr", False),
    ("U4_qwen3_vl_4b", True),
    ("U3_gemma4_e2b", False),
    ("G1_ovisocr3_x4v", False),
    ("G2_lightonocr3_4b", False),
)

SINK_KEYS: tuple[str, ...] = (
    "a_pre_mean",
    "top4_vis_sink",
    "alpha_vis_raw_mean",
    "alpha_vis_nosink_mean",
    "h_vis_nosink_mean",
    "vis_max_nosink_mean",
    "gate_mean",
)


def _canonical_sha256(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _partition_rows_by_split(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "fit": [],
        "cal": [],
        "blind": [],
        "fit_clean": [],
        "blind_clean": [],
        "cord_v2": [],
    }
    for r in rows:
        sp = str(r.get("split") or "")
        if sp in buckets:
            buckets[sp].append(dict(r))
    return buckets


def _summarize_sink(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rows)}
    for k in SINK_KEYS:
        vals = [
            float((r.get("attn_metrics") or {}).get(k))
            for r in rows
            if (r.get("attn_metrics") or {}).get(k) is not None
            and math.isfinite(float((r.get("attn_metrics") or {}).get(k)))
        ]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": round(float(np.mean(arr)), 6),
                "sd": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6),
                "median": round(float(np.median(arr)), 6),
                "p10": round(float(np.percentile(arr, 10)), 6),
                "p90": round(float(np.percentile(arr, 90)), 6),
            }
        else:
            out[k] = None
    return out


def _extract_sink_vals(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.asarray(
        [
            float((r.get("attn_metrics") or {}).get(key))
            for r in rows
            if (r.get("attn_metrics") or {}).get(key) is not None
            and math.isfinite(float((r.get("attn_metrics") or {}).get(key)))
        ],
        dtype=np.float64,
    )


def _compare_sink_groups(
    rows_map: Mapping[str, Sequence[Mapping[str, Any]]],
    group_a: Sequence[str],
    group_b: Sequence[str],
    label: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {"group_a": list(group_a), "group_b": list(group_b), "label": label, "metrics": {}}
    for k in ("a_pre_mean", "top4_vis_sink", "alpha_vis_raw_mean", "alpha_vis_nosink_mean"):
        va = np.concatenate([_extract_sink_vals(rows_map[m], k) for m in group_a])
        vb = np.concatenate([_extract_sink_vals(rows_map[m], k) for m in group_b])
        stat, pval = mannwhitneyu(va, vb, alternative="two-sided")
        ma = float(np.mean(va))
        mb = float(np.mean(vb))
        ratio = ma / mb if abs(mb) > 1e-12 else None
        out["metrics"][k] = {
            "n_a": int(va.size),
            "n_b": int(vb.size),
            "mean_a": round(ma, 6),
            "mean_b": round(mb, 6),
            "ratio_a_over_b": round(ratio, 4) if ratio is not None else None,
            "diff_a_minus_b": round(ma - mb, 6),
            "mwu_u": float(stat),
            "mwu_p": float(pval),
        }
    return out


def build_preregistration_bundle(
    *,
    manifest_path: Path,
    receipts_dir: Path,
    l2: float = 2.0,
    err_threshold: float = 0.85,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models_bundle: dict[str, Any] = {}
    for mk, use_ctrl in LADDER_SPEC:
        pages_path = receipts_dir / f"wave2b_pages_{mk}.jsonl"
        parts = _partition_rows_by_split(_read_jsonl(pages_path))
        sub_manifest = (
            {**manifest["ctrl240"], "manifest_sha256": manifest["manifest_sha256"]}
            if use_ctrl
            else manifest
        )
        frozen = fp.freeze_preregistration(
            model_key=mk,
            manifest=sub_manifest,
            fit_rows=parts["fit"],
            cal_rows=parts["cal"],
            l2=l2,
            err_threshold=err_threshold,
            strict_n=True,
        )
        expected_blind_sha = (
            manifest["ctrl240_blind_ids_sha256"] if use_ctrl else manifest["blind_ids_sha256"]
        )
        if frozen["blind_ids_sha256"] != expected_blind_sha:
            raise AssertionError(f"Blind SHA mismatch for {mk}")
        frozen["manifest_view"] = "ctrl240" if use_ctrl else "full450"
        models_bundle[mk] = frozen

    bundle: dict[str, Any] = {
        "schema_version": "paper08_wave2b_preregistration_bundle_v2",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_sha256": manifest["manifest_sha256"],
        "blind_ids_sha256_full": manifest["blind_ids_sha256"],
        "blind_ids_sha256_ctrl240": manifest["ctrl240_blind_ids_sha256"],
        "blind_jsonl_opened": False,
        "n_models_preregistered": len(models_bundle),
        "n_detectors_per_model": len(fp.PREREG_MODEL_SPECS),
        "models": models_bundle,
    }
    bundle["bundle_sha256"] = _canonical_sha256(bundle)
    return bundle


def evaluate_bundle_blind(
    *,
    prereg_bundle: Mapping[str, Any],
    receipts_dir: Path,
    prereg_commit_sha: str = "",
    prereg_commit_utc: str = "",
    n_boot: int = 10000,
    seed: int = 20261209,
    strict_hash: bool = True,
) -> dict[str, Any]:
    if strict_hash:
        eb.verify_preregistration_bundle_hash(prereg_bundle)

    ladder = [mk for mk, _ in LADDER_SPEC]
    models_audit: dict[str, Any] = {}
    sink_per_model_blind: dict[str, Any] = {}
    sink_per_model_all: dict[str, Any] = {}
    blind_rows_by_model: dict[str, list[dict[str, Any]]] = {}
    all_rows_by_model: dict[str, list[dict[str, Any]]] = {}
    ocr_summary: dict[str, Any] = {}

    for mk in ladder:
        all_rows = _read_jsonl(receipts_dir / f"wave2b_pages_{mk}.jsonl")
        parts = _partition_rows_by_split(all_rows)
        manifest_view = str(prereg_bundle["models"][mk].get("manifest_view", "full450"))
        # Passes the bundle directly into evaluate_wave2b_blind(..., strict_hash=True)!
        audit = eb.evaluate_wave2b_blind(
            prereg=prereg_bundle,
            model_key=mk,
            blind_rows=parts["blind"],
            blind_clean_rows=parts["blind_clean"],
            cord_v2_rows=parts["cord_v2"],
            fit_rows=parts["fit"],
            n_boot=n_boot,
            seed=seed,
            strict_hash=strict_hash,
        )
        audit["manifest_view"] = manifest_view
        audit["sink_anatomy_blind"] = _summarize_sink(parts["blind"])
        audit["sink_anatomy_all"] = _summarize_sink(all_rows)

        models_audit[mk] = audit
        blind_rows_by_model[mk] = parts["blind"]
        all_rows_by_model[mk] = all_rows
        sink_per_model_blind[mk] = audit["sink_anatomy_blind"]
        sink_per_model_all[mk] = audit["sink_anatomy_all"]

        ocr_summary[mk] = {
            "n_blind": audit["n_blind"],
            "mean_canonical_score": audit["mean_canonical_score"],
            "mean_raw_score": audit["mean_raw_score"],
            "n_err_lt_85": audit["n_blind_err_lt_85"],
            "err_rate_lt_85": audit["err_rate_lt_85"],
            "n_invalid": audit["n_blind_invalid"],
            "n_truncated": audit["n_truncated"],
            "truncation_rate": audit["truncation_rate"],
            "n_hc2_blind": audit["n_hc2_blind"],
            "n_hc2_err_lt_85": audit["n_hc2_err_lt_85"],
            "per_suite": audit["suite_summary"],
        }

    sink_comparisons: dict[str, Any] = {}
    for scope_name, rmap in (("blind", blind_rows_by_model), ("all_pages", all_rows_by_model)):
        sink_comparisons[scope_name] = {
            "full_ungated_vs_gated": _compare_sink_groups(
                rmap,
                ("U1_lightonocr2", "U2_glm_ocr", "U4_qwen3_vl_4b"),
                ("G1_ovisocr3_x4v", "G2_lightonocr3_4b"),
                "Full-softmax ungated (U1,U2,U4) vs Gated (G1,G2)",
            ),
            "all_ungated_vs_gated": _compare_sink_groups(
                rmap,
                ("U1_lightonocr2", "U2_glm_ocr", "U4_qwen3_vl_4b", "U3_gemma4_e2b"),
                ("G1_ovisocr3_x4v", "G2_lightonocr3_4b"),
                "All ungated (U1,U2,U4,U3) vs Gated (G1,G2)",
            ),
            "same_vendor_u1_vs_g2": _compare_sink_groups(
                rmap,
                ("U1_lightonocr2",),
                ("G2_lightonocr3_4b",),
                "Same-vendor U1 LightOnOCR-2-1B vs G2 LightOnOCR-3-4B",
            ),
            "same_family_u4_vs_g1g2": _compare_sink_groups(
                rmap,
                ("U4_qwen3_vl_4b",),
                ("G1_ovisocr3_x4v", "G2_lightonocr3_4b"),
                "Same-family U4 Qwen3-VL-4B vs G1/G2 Qwen3.5-VL gated",
            ),
        }

    summary: dict[str, Any] = {
        "schema_version": "paper08_wave2b_blind_summary_v1",
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preregistration_commit_sha": prereg_commit_sha,
        "preregistration_commit_utc": prereg_commit_utc,
        "preregistration_bundle_sha256": str(prereg_bundle.get("bundle_sha256", "")),
        "manifest_sha256": str(prereg_bundle.get("manifest_sha256", "")),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "ladder_order": ladder,
        "cross_model_ocr_summary": ocr_summary,
        "cross_model_sink_anatomy": {
            "per_model_blind": sink_per_model_blind,
            "per_model_all": sink_per_model_all,
            "comparisons": sink_comparisons,
        },
        "models": models_audit,
    }
    summary["summary_sha256"] = _canonical_sha256(summary)
    return summary


def _diff_structures(
    committed: Any,
    replayed: Any,
    *,
    path: str = "$",
    ignore_keys: set[str] | None = None,
    allow_extra_replayed_keys: set[str] | None = None,
    mismatches: list[str] | None = None,
    max_mismatches: int = 25,
) -> list[str]:
    if mismatches is None:
        mismatches = []
    if len(mismatches) >= max_mismatches:
        return mismatches
    ign = ignore_keys or set()
    allow_extra = allow_extra_replayed_keys or set()

    if isinstance(committed, Mapping) and isinstance(replayed, Mapping):
        c_keys = set(committed.keys()) - ign
        r_keys = set(replayed.keys()) - ign
        for k in sorted(c_keys - r_keys):
            mismatches.append(f"{path}.{k}: missing in replayed")
        for k in sorted(r_keys - c_keys):
            if k not in allow_extra:
                mismatches.append(f"{path}.{k}: unexpected extra key in replayed")
        for k in sorted(c_keys & r_keys):
            _diff_structures(
                committed[k],
                replayed[k],
                path=f"{path}.{k}",
                ignore_keys=ign,
                allow_extra_replayed_keys=allow_extra,
                mismatches=mismatches,
                max_mismatches=max_mismatches,
            )
            if len(mismatches) >= max_mismatches:
                break
        return mismatches

    if isinstance(committed, list) and isinstance(replayed, list):
        if len(committed) != len(replayed):
            mismatches.append(f"{path}: list len committed={len(committed)} != replayed={len(replayed)}")
            return mismatches
        for idx, (cv, rv) in enumerate(zip(committed, replayed)):
            _diff_structures(
                cv,
                rv,
                path=f"{path}[{idx}]",
                ignore_keys=ign,
                allow_extra_replayed_keys=allow_extra,
                mismatches=mismatches,
                max_mismatches=max_mismatches,
            )
            if len(mismatches) >= max_mismatches:
                break
        return mismatches

    if isinstance(committed, float) and isinstance(replayed, float):
        if not math.isclose(committed, replayed, rel_tol=1e-12, abs_tol=1e-12):
            mismatches.append(f"{path}: float committed={committed!r} != replayed={replayed!r}")
        return mismatches

    if committed != replayed:
        mismatches.append(f"{path}: committed={committed!r} != replayed={replayed!r}")
    return mismatches


def run_readonly_check(
    *,
    manifest_path: Path,
    prereg_path: Path,
    blind_summary_path: Path,
    receipts_dir: Path,
) -> dict[str, Any]:
    committed_prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    committed_blind = json.loads(blind_summary_path.read_text(encoding="utf-8"))

    # 1. Verify committed cryptographic digests (Commit A bundle + inner models, Commit B summary)
    eb.verify_preregistration_bundle_hash(committed_prereg)
    for mk, _ in LADDER_SPEC:
        eb.resolve_preregistration(committed_prereg, model_key=mk, strict_hash=True)

    blind_check_copy = {k: v for k, v in committed_blind.items() if k != "summary_sha256"}
    if _canonical_sha256(blind_check_copy) != committed_blind.get("summary_sha256"):
        raise AssertionError("Committed wave2b_blind_summary.json summary_sha256 mismatch!")

    # 2. Replay Fit+Cal freezing and verify 0 mismatches vs Commit A
    replayed_prereg = build_preregistration_bundle(
        manifest_path=manifest_path,
        receipts_dir=receipts_dir,
    )
    prereg_mismatches = _diff_structures(
        committed_prereg,
        replayed_prereg,
        ignore_keys={"created_utc", "preregistration_sha256", "bundle_sha256"},
    )

    # 3. Replay single-shot Blind evaluation directly from committed Commit A bundle
    replayed_blind = evaluate_bundle_blind(
        prereg_bundle=committed_prereg,
        receipts_dir=receipts_dir,
        prereg_commit_sha=str(committed_blind.get("preregistration_commit_sha", "")),
        prereg_commit_utc=str(committed_blind.get("preregistration_commit_utc", "")),
        n_boot=int(committed_blind.get("n_boot", 10000)),
        seed=int(committed_blind.get("seed", 20261209)),
        strict_hash=True,
    )
    blind_mismatches = _diff_structures(
        committed_blind,
        replayed_blind,
        ignore_keys={"evaluated_utc", "summary_sha256"},
        allow_extra_replayed_keys={"canonical_score"},
    )

    # 4. Collect P2-2 canonical_score vs raw score clean->real counterfactual diagnostic
    canonical_cf_diag: dict[str, Any] = {}
    for mk, _ in LADDER_SPEC:
        cf = replayed_blind["models"][mk]["paired_clean_to_real_counterfactual"]
        all_sh = cf["all_pairs_shifts"]
        canonical_cf_diag[mk] = {
            "n_pairs": cf["n_pairs"],
            "raw_score_clean_mean": all_sh["score"]["clean_mean"],
            "raw_score_real_mean": all_sh["score"]["real_mean"],
            "raw_score_delta": all_sh["score"]["mean_delta"],
            "raw_score_p": all_sh["score"]["p_value"],
            "canonical_score_clean_mean": all_sh["canonical_score"]["clean_mean"],
            "canonical_score_real_mean": all_sh["canonical_score"]["real_mean"],
            "canonical_score_delta": all_sh["canonical_score"]["mean_delta"],
            "canonical_score_p": all_sh["canonical_score"]["p_value"],
        }

    passed = len(prereg_mismatches) == 0 and len(blind_mismatches) == 0
    return {
        "mode": "check",
        "passed": passed,
        "commit_a_bundle_sha256_verified": True,
        "commit_a_all_6_inner_sha256_verified": True,
        "commit_b_summary_sha256_verified": True,
        "prereg_replay_mismatches": len(prereg_mismatches),
        "blind_replay_mismatches": len(blind_mismatches),
        "prereg_mismatch_samples": prereg_mismatches,
        "blind_mismatch_samples": blind_mismatches,
        "canonical_vs_raw_clean_real_diagnostic": canonical_cf_diag,
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Deterministic 6-VLM Wave 2B bundle freezer, blind evaluator, and read-only replay auditor."
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true", help="Replay Fit+Cal pre-registration freeze across all 6 models.")
    mode.add_argument("--evaluate", action="store_true", help="Run single-shot blind evaluation from a frozen bundle.")
    mode.add_argument(
        "--check",
        action="store_true",
        help="Read-only replay audit verifying 0 mismatches vs committed Commit A & Commit B receipts.",
    )
    ap.add_argument("--manifest", default=str(RECEIPTS_DIR / "wave2b_panel_manifest.json"))
    ap.add_argument("--receipts-dir", default=str(RECEIPTS_DIR))
    ap.add_argument("--preregistration", default=str(RECEIPTS_DIR / "wave2b_preregistration_frozen.json"))
    ap.add_argument("--blind-summary", default=str(RECEIPTS_DIR / "wave2b_blind_summary.json"))
    ap.add_argument("--out-json", default=None, help="Output JSON path (required for --freeze and --evaluate).")
    ap.add_argument("--prereg-commit-sha", default="")
    ap.add_argument("--prereg-commit-utc", default="")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args(argv)

    manifest_path = Path(args.manifest)
    receipts_dir = Path(args.receipts_dir)

    if args.check:
        report = run_readonly_check(
            manifest_path=manifest_path,
            prereg_path=Path(args.preregistration),
            blind_summary_path=Path(args.blind_summary),
            receipts_dir=receipts_dir,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
        if not report["passed"]:
            sys.exit(1)
        return

    if not args.out_json:
        ap.error("--out-json is required with --freeze or --evaluate")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        bundle = build_preregistration_bundle(manifest_path=manifest_path, receipts_dir=receipts_dir)
        out_path.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "mode": "freeze",
                    "out_json": out_path.name,
                    "bundle_sha256": bundle["bundle_sha256"],
                    "n_models": bundle["n_models_preregistered"],
                    "n_detectors": bundle["n_detectors_per_model"],
                },
                indent=2,
            )
        )
        return

    prereg_bundle = json.loads(Path(args.preregistration).read_text(encoding="utf-8"))
    summary = evaluate_bundle_blind(
        prereg_bundle=prereg_bundle,
        receipts_dir=receipts_dir,
        prereg_commit_sha=args.prereg_commit_sha,
        prereg_commit_utc=args.prereg_commit_utc,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        strict_hash=True,
    )
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "mode": "evaluate",
                "out_json": out_path.name,
                "summary_sha256": summary["summary_sha256"],
                "n_models": len(summary["models"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
