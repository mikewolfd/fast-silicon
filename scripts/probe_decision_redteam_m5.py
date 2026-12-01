"""Hardware follow-up and saved-artifact slicing utilities for decision-model Red Team checks."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import time
from typing import Any


def wilson_ci95(hits: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson confidence interval ``(low, high)`` in [0, 1]."""
    if total <= 0:
        return 0.0, 1.0
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_p(b_only: int, c_only: int) -> float:
    """Two-sided exact McNemar binomial p-value for paired discordant counts ``(b_only, c_only)``."""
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


def _load_records_map(path: Path, id_key: str) -> dict[str, dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if not stripped:
        return {}
    rows: list[Any]
    parsed_whole = None
    if stripped[0] in ("{", "["):
        try:
            parsed_whole = json.loads(stripped)
        except json.JSONDecodeError:
            parsed_whole = None
    if parsed_whole is not None:
        if isinstance(parsed_whole, dict):
            if isinstance(parsed_whole.get("items"), list):
                rows = parsed_whole["items"]
            elif id_key in parsed_whole:
                rows = [parsed_whole]
            else:
                raise ValueError(f"Expected 'items' list or object with {id_key!r} in {path}")
        elif isinstance(parsed_whole, list):
            rows = parsed_whole
        else:
            raise ValueError(f"Unexpected JSON top-level type in {path}")
        raw_sources = [(i + 1, row) for i, row in enumerate(rows)]
    else:
        raw_sources = []
        for line_no, raw in enumerate(text.splitlines(), 1):
            if raw.strip():
                raw_sources.append((line_no, json.loads(raw)))

    out: dict[str, dict[str, Any]] = {}
    for idx, row in raw_sources:
        if not isinstance(row, dict) or id_key not in row:
            raise ValueError(f"Expected object with {id_key!r} at {path}:{idx}")
        ident = str(row[id_key])
        if ident in out:
            raise ValueError(f"Duplicate {id_key!r}={ident!r} in {path}")
        out[ident] = row
    return out


_load_jsonl_map = _load_records_map


def _extract_correct(row: Mapping[str, Any]) -> bool:
    for key in ("correct", "is_correct", "hit"):
        if key in row and row[key] is not None:
            return bool(row[key])
    if row.get("pick") is not None and row.get("gold") is not None:
        return row["pick"] == row["gold"]
    raise KeyError(f"No correctness key or pick/gold pair present in row {row!r}")


def _extract_truncated(row: Mapping[str, Any], flags: Sequence[str]) -> bool:
    for key in flags:
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, bool):
            if val:
                return True
        elif isinstance(val, (int, float)):
            if val > 0:
                return True
        elif val:
            return True
    return False


def analyze_c1_slice(
    skywork_rows: Mapping[str, Mapping[str, Any]],
    genrm_rows: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute paired Skywork vs GenRM comparison on all shared items and on the untruncated intersection."""
    shared_ids = sorted(skywork_rows.keys() & genrm_rows.keys())
    if not shared_ids:
        raise ValueError("No overlapping item IDs between Skywork and GenRM inputs.")

    has_subsets = any(
        isinstance((skywork_rows[i].get("subset") or genrm_rows[i].get("subset")), str)
        and str(skywork_rows[i].get("subset") or genrm_rows[i].get("subset")).strip()
        for i in shared_ids
    )

    def _summarize(ids: Sequence[str], *, include_subsets: bool = False) -> dict[str, Any]:
        n = len(ids)
        sky_hits = 0
        gen_hits = 0
        sky_only = 0
        gen_only = 0
        by_sub_ids: dict[str, list[str]] = {}
        for ident in ids:
            s_ok = _extract_correct(skywork_rows[ident])
            g_ok = _extract_correct(genrm_rows[ident])
            sky_hits += int(s_ok)
            gen_hits += int(g_ok)
            if s_ok and not g_ok:
                sky_only += 1
            elif g_ok and not s_ok:
                gen_only += 1
            if include_subsets and has_subsets:
                sub = skywork_rows[ident].get("subset") or genrm_rows[ident].get("subset")
                if isinstance(sub, str) and sub.strip():
                    by_sub_ids.setdefault(sub.strip(), []).append(ident)
        sky_acc = (sky_hits / n) if n else None
        gen_acc = (gen_hits / n) if n else None
        summary: dict[str, Any] = {
            "n": n,
            "skywork_correct": sky_hits,
            "skywork_acc": sky_acc,
            "skywork_wilson95": list(wilson_ci95(sky_hits, n)) if n else None,
            "genrm_correct": gen_hits,
            "genrm_acc": gen_acc,
            "genrm_wilson95": list(wilson_ci95(gen_hits, n)) if n else None,
            "paired_diff": (sky_acc - gen_acc) if (sky_acc is not None and gen_acc is not None) else None,
            "skywork_only": sky_only,
            "genrm_only": gen_only,
            "exact_mcnemar_p": exact_mcnemar_p(sky_only, gen_only),
        }
        if include_subsets and by_sub_ids:
            summary["by_subset"] = {k: _summarize(v) for k, v in sorted(by_sub_ids.items())}
        return summary

    trunc_flags = (
        "truncated",
        "is_truncated",
        "context_truncated",
        "input_truncated",
        "prompt_truncated",
        "cand_truncated",
        "possibly_cropped",
        "truncated_candidates",
    )
    untruncated_ids: list[str] = []
    truncated_ids: list[str] = []
    sky_trunc = 0
    gen_trunc = 0
    for ident in shared_ids:
        st = _extract_truncated(skywork_rows[ident], trunc_flags)
        gt = _extract_truncated(genrm_rows[ident], trunc_flags)
        sky_trunc += int(st)
        gen_trunc += int(gt)
        if not st and not gt:
            untruncated_ids.append(ident)
        else:
            truncated_ids.append(ident)

    return {
        "all_shared": _summarize(shared_ids, include_subsets=True),
        "skywork_truncated": sky_trunc,
        "genrm_truncated": gen_trunc,
        "untruncated_intersection": _summarize(untruncated_ids, include_subsets=True),
        "truncated_only": _summarize(truncated_ids, include_subsets=True),
    }


def _mx_peak_gb() -> float | None:
    try:
        import mlx.core as mx

        mx.synchronize()
        return round(float(mx.get_peak_memory()) / (1024**3), 4)
    except Exception:
        return None


def _mx_reset_peak() -> None:
    try:
        import mlx.core as mx

        mx.synchronize()
        mx.reset_peak_memory()
    except Exception:
        pass


def _cmd_genrm_fp32_head(args: argparse.Namespace) -> int:
    from fast_decision_models import _determinism_cases as fixture
    from fast_decision_models._common import acquire_hw_lock
    from fast_decision_models.calibration import CalibrationProfile
    from fast_decision_models.genrm import GenRMScorer, load_ragtruth_profile

    cases = (
        [json.loads(line) for line in args.cases_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.cases_jsonl
        else list(fixture.JUDGE_CASES)
    )
    numeric = CalibrationProfile("probe", "ragtruth", "platt", threshold=load_ragtruth_profile().threshold)
    reports: dict[str, Any] = {}
    with acquire_hw_lock("probe_genrm_fp32_head"):
        for fp32 in (False, True):
            label = "fp32_candidates" if fp32 else "bf16_full_vocab"
            with GenRMScorer(model_dir=args.qwen_model_dir, batch_size=1, fp32_candidate_head=fp32) as scorer:
                _ = scorer.decide_ragtruth_faithfulness(cases[: min(2, len(cases))], profile=numeric)
                _mx_reset_peak()
                t0 = time.perf_counter()
                rows = scorer.decide_ragtruth_faithfulness(cases, profile=numeric)
                wall = time.perf_counter() - t0
                peak = _mx_peak_gb()
            reports[label] = {
                "wall_sec": round(wall, 4),
                "peak_mlx_gb": peak,
                "fingerprint": dict(rows[0].fingerprint or {}) if rows else None,
                "scores": [row.score for row in rows],
            }
    base_s = reports["bf16_full_vocab"]["scores"]
    fp32_s = reports["fp32_candidates"]["scores"]
    diffs = [abs(a - b) for a, b in zip(base_s, fp32_s, strict=True)]
    payload = {
        "n_cases": len(cases),
        "bf16_full_vocab": reports["bf16_full_vocab"],
        "fp32_candidates": reports["fp32_candidates"],
        "max_abs_score_diff": max(diffs) if diffs else 0.0,
        "mean_abs_score_diff": (sum(diffs) / len(diffs)) if diffs else 0.0,
        "bf16_lattice_diffs": [round(a - round(a * 8.0) / 8.0, 6) for a in base_s[:8]],
        "fp32_lattice_diffs": [round(b - round(b * 8.0) / 8.0, 6) for b in fp32_s[:8]],
    }
    _emit(payload, args.output)
    return 0


def _cmd_capture_negative_cases(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from fast_decision_models import _determinism_cases as fixture
    from fast_decision_models._common import acquire_hw_lock
    from fast_decision_models._determinism import behaviour_digest
    from fast_decision_models.genrm import GenRMScorer, load_ragtruth_profile

    profile = load_ragtruth_profile()
    numeric = replace(profile, fingerprint=None, verified_on=None, behaviour_digest=None)
    with acquire_hw_lock("probe_capture_negative"), GenRMScorer(
        model_dir=args.qwen_model_dir, batch_size=1,
    ) as scorer:
        rows = scorer.decide_ragtruth_faithfulness(fixture.JUDGE_NEGATIVE_CANDIDATE_CASES, profile=numeric)
    vectors = [(row.score,) for row in rows]
    payload = {
        "n_cases": len(rows),
        "fingerprint": dict(rows[0].fingerprint or {}) if rows else None,
        "negative_scores": vectors,
        "negative_digest": behaviour_digest(vectors),
        "verdicts": [row.verdict for row in rows],
        "reasons": [row.reason for row in rows],
        "token_counts": [row.token_count for row in rows],
        "combined_with_judge_digest": behaviour_digest([*fixture.JUDGE_SCORES, *vectors]),
    }
    _emit(payload, args.output)
    return 0


def _cmd_skywork_precision_cache(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from fast_decision_models import _determinism_cases as fixture
    from fast_decision_models._common import acquire_hw_lock
    from fast_decision_models.reward_model import RewardModelScorer, load_reward_profile

    cases = (
        [json.loads(line) for line in args.cases_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.cases_jsonl
        else list(fixture.REWARD_CASES)
    )
    numeric = replace(load_reward_profile(), fingerprint=None, verified_on=None, behaviour_digest=None)
    runs: dict[str, Any] = {}
    with acquire_hw_lock("probe_skywork_precision_cache"):
        for label, b_dtype, cache_flag in (
            ("auto_nocache", "auto", False),
            ("auto_kv_prefix", "auto", True),
            ("float32_nocache", "float32", False),
            ("float32_kv_prefix", "float32", True),
        ):
            with RewardModelScorer(
                model_dir=args.reward_model_dir,
                local_files_only=True,
                profile=numeric,
                backbone_dtype=b_dtype,
                reuse_prompt_cache=cache_flag,
            ) as scorer:
                _ = scorer.score_best_of_k(cases[: min(1, len(cases))])
                _mx_reset_peak()
                t0 = time.perf_counter()
                res = scorer.score_best_of_k(cases)
                wall = time.perf_counter() - t0
                peak = _mx_peak_gb()
            runs[label] = {
                "wall_sec": round(wall, 4),
                "peak_mlx_gb": peak,
                "fingerprint": dict(res[0].fingerprint or {}) if res else None,
                "scores": [r.scores for r in res],
                "best_idxs": [r.best_idx for r in res],
            }

    def _cmp(a_name: str, b_name: str) -> dict[str, Any]:
        sa, sb = runs[a_name]["scores"], runs[b_name]["scores"]
        ba, bb = runs[a_name]["best_idxs"], runs[b_name]["best_idxs"]
        raw_d = [abs(x - y) for va, vb in zip(sa, sb, strict=True) for x, y in zip(va, vb, strict=True)]
        lead_d = [abs((va[0] - va[1]) - (vb[0] - vb[1])) for va, vb in zip(sa, sb, strict=True)]
        return {
            "max_raw_diff": max(raw_d) if raw_d else 0.0,
            "max_lead_diff": max(lead_d) if lead_d else 0.0,
            "winner_flips": sum(x != y for x, y in zip(ba, bb, strict=True)),
        }

    payload = {
        "n_cases": len(cases),
        "timings_sec": {k: v["wall_sec"] for k, v in runs.items()},
        "peak_mlx_gb": {k: v["peak_mlx_gb"] for k, v in runs.items()},
        "auto_vs_kv_prefix": _cmp("auto_nocache", "auto_kv_prefix"),
        "auto_vs_float32": _cmp("auto_nocache", "float32_nocache"),
        "float32_vs_kv_prefix": _cmp("float32_nocache", "float32_kv_prefix"),
    }
    _emit(payload, args.output)
    return 0


def _cmd_analyze_c1_slice(args: argparse.Namespace) -> int:
    sky = _load_records_map(args.skywork_jsonl, args.id_key)
    gen = _load_records_map(args.genrm_jsonl, args.id_key)
    payload = analyze_c1_slice(sky, gen)
    _emit(payload, args.output)
    return 0


def _emit(payload: Mapping[str, Any], output: Path | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text, end="")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("genrm-fp32-head", help="Compare B=1 BF16 full-vocab head vs 8-row FP32 candidate head")
    p1.add_argument("--qwen-model-dir", type=Path, default=None)
    p1.add_argument("--cases-jsonl", type=Path, default=None)
    p1.add_argument("--output", type=Path, default=None)
    p1.set_defaults(func=_cmd_genrm_fp32_head)

    p2 = sub.add_parser("capture-negative-cases", help="Score negative contradiction probes with B=1 GenRM")
    p2.add_argument("--qwen-model-dir", type=Path, default=None)
    p2.add_argument("--output", type=Path, default=None)
    p2.set_defaults(func=_cmd_capture_negative_cases)

    p3 = sub.add_parser("skywork-precision-cache", help="Compare Skywork auto vs float32 backbone and KV prefix reuse")
    p3.add_argument("--reward-model-dir", type=Path, default=None)
    p3.add_argument("--cases-jsonl", type=Path, default=None)
    p3.add_argument("--output", type=Path, default=None)
    p3.set_defaults(func=_cmd_skywork_precision_cache)

    p4 = sub.add_parser("analyze-c1-slice", help="Evaluate saved C1 JSONLs strictly on the untruncated intersection")
    p4.add_argument("--skywork-jsonl", type=Path, required=True)
    p4.add_argument("--genrm-jsonl", type=Path, required=True)
    p4.add_argument("--id-key", default="id")
    p4.add_argument("--output", type=Path, default=None)
    p4.set_defaults(func=_cmd_analyze_c1_slice)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
