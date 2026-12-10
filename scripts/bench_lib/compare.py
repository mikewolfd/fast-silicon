"""Canonical benchmark comparison keys, gauntlet diffing, and stock MLX comparison logic (zero MLX imports)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FAST_SHARED_SRC = _REPO_ROOT / "packages" / "fast-shared" / "src"
if _FAST_SHARED_SRC.is_dir() and str(_FAST_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_FAST_SHARED_SRC))

from fast_shared.outcome_eval import DEFAULT_LOSSLESS_TOLERANCE, evaluate_promotion_gates

from .registry import STOCK_MLX_PAIR_FILTERS


def _extract_llguidance(rec: Mapping[str, Any]) -> Any:
    diag = rec.get("diagnostics")
    diag_map = diag if isinstance(diag, Mapping) else {}
    return diag_map.get("llguidance") if "llguidance" in diag_map else diag_map.get("llguidance_enabled")


def _compare_record_key(rec: Mapping[str, Any]) -> tuple[str, int, str, Any, Any]:
    """Disambiguating comparison key preventing Cat 2 (Laya/Kev) and Cat 4/7 (llg_on/llg_off) collisions."""
    diag = rec.get("diagnostics")
    diag_map = diag if isinstance(diag, Mapping) else {}
    raw_cat = rec.get("category", -1)
    cat = -1 if raw_cat is None else int(raw_cat)
    return (
        str(rec.get("package", "")),
        cat,
        str(rec.get("benchmark", "")),
        diag_map.get("backend"),
        _extract_llguidance(rec),
    )


compare_record_key = _compare_record_key


def _peak_mem_gb(rec: Mapping[str, Any]) -> float | None:
    mem4 = rec.get("memory_4bucket_gb")
    if not isinstance(mem4, Mapping):
        return None
    val = (
        mem4.get("peak_combined_with_model_mapped_gb")
        or mem4.get("combined_with_model_mapped_gb")
        or mem4.get("mlx_peak_gb")
    )
    return float(val) if isinstance(val, (int, float)) else None


def compare_gauntlet_reports(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    gate_profile: str = "lossless",
    lossless_tolerance: float = DEFAULT_LOSSLESS_TOLERANCE,
    min_eot_ratio: float = 1.0,
    host_mem_gb: float | None = None,
) -> list[dict[str, Any]]:
    """Compare two saved gauntlet JSON reports across matching ``(package, category, benchmark, backend, llguidance)``."""
    base_buckets: dict[tuple[str, int, str, Any, Any], list[dict[str, Any]]] = {}
    for rec in baseline.get("results", ()):
        if isinstance(rec, dict) and rec.get("status") == "ok":
            base_buckets.setdefault(_compare_record_key(rec), []).append(rec)

    rows: list[dict[str, Any]] = []
    for rec in candidate.get("results", ()):
        if not isinstance(rec, dict):
            continue
        key = _compare_record_key(rec)
        bucket = base_buckets.get(key)
        if not bucket:
            continue
        if len(bucket) == 1:
            base_rec = bucket[0]
        else:
            exact = [r for r in bucket if r.get("config_label") == rec.get("config_label")]
            if len(exact) != 1:
                diag = rec.get("diagnostics") if isinstance(rec.get("diagnostics"), Mapping) else {}
                rows.append(
                    {
                        "package": rec.get("package"),
                        "category": rec.get("category"),
                        "benchmark": rec.get("benchmark"),
                        "backend": diag.get("backend"),
                        "llguidance": _extract_llguidance(rec),
                        "baseline_score": None,
                        "candidate_score": round(float(rec.get("objective_score_e2e") or 0.0), 4),
                        "delta_score": None,
                        "se_paired": None,
                        "baseline_wall_s": None,
                        "candidate_wall_s": round(float(rec.get("wall_sec") or 0.0), 2),
                        "wall_speedup_x": None,
                        "eot_ratio_x": None,
                        "verdict": "FAIL",
                        "reasons": [f"Ambiguous baseline match ({len(bucket)} records) for key {key}"],
                    }
                )
                continue
            base_rec = exact[0]

        b_score = float(base_rec.get("objective_score_e2e") or 0.0)
        c_score = float(rec.get("objective_score_e2e") or 0.0)
        b_wall = float(base_rec.get("wall_sec") or 0.0)
        c_wall = float(rec.get("wall_sec") or 0.0)
        b_eot = float(base_rec.get("effective_outcome_per_sec") or 0.0)
        c_eot = float(rec.get("effective_outcome_per_sec") or 0.0)
        speedup = (b_wall / c_wall) if (b_wall > 0 and c_wall > 0) else None
        eot_ratio = (c_eot / b_eot) if (b_eot > 0 and c_eot > 0) else None

        verdict = "INFO"
        reasons: list[str] = []
        se_paired: float | None = None
        if (
            rec.get("status") == "ok"
            and base_rec.get("per_item_effective_scores")
            and rec.get("per_item_effective_scores")
        ):
            if len(base_rec["per_item_effective_scores"]) == len(rec["per_item_effective_scores"]):
                ev = evaluate_promotion_gates(
                    base_rec,
                    rec,
                    profile=gate_profile,
                    lossless_tolerance=lossless_tolerance,
                    min_eot_ratio=min_eot_ratio,
                    host_mem_gb=host_mem_gb,
                )
                verdict = ev.verdict
                reasons = list(ev.reasons)
                se_paired = ev.to_dict().get("se_paired")

        diag = rec.get("diagnostics") if isinstance(rec.get("diagnostics"), Mapping) else {}
        rows.append(
            {
                "package": rec.get("package"),
                "category": rec.get("category"),
                "benchmark": rec.get("benchmark"),
                "backend": diag.get("backend"),
                "llguidance": _extract_llguidance(rec),
                "baseline_score": round(b_score, 4),
                "candidate_score": round(c_score, 4),
                "delta_score": round(c_score - b_score, 4),
                "se_paired": round(float(se_paired), 4) if se_paired is not None else None,
                "baseline_wall_s": round(b_wall, 2),
                "candidate_wall_s": round(c_wall, 2),
                "wall_speedup_x": round(speedup, 3) if speedup is not None else None,
                "eot_ratio_x": round(eot_ratio, 3) if eot_ratio is not None else None,
                "verdict": verdict,
                "reasons": reasons,
            }
        )
    return rows


def _record_doc_pooling(rec: Mapping[str, Any]) -> str | None:
    """Return effective LongEmbed doc-pooling mode recorded on ``rec``, or ``None`` if absent."""
    diag = rec.get("diagnostics") or {}
    if isinstance(diag, Mapping):
        dp = diag.get("pplx_doc_pooling") or diag.get("doc_pooling")
        if dp is not None and str(dp).strip():
            return str(dp).strip()
    subs = rec.get("sub_benchmarks") or {}
    if isinstance(subs, Mapping):
        found: set[str] = set()
        for k, v in subs.items():
            if str(k).startswith("longembed_") and isinstance(v, Mapping) and v.get("doc_pooling"):
                found.add(str(v["doc_pooling"]).strip())
        if len(found) == 1:
            return next(iter(found))
        if len(found) > 1:
            return ",".join(sorted(found))
    return None


def compute_stock_mlx_comparisons(
    results: Sequence[Mapping[str, Any]],
    *,
    lossless_tolerance: float = DEFAULT_LOSSLESS_TOLERANCE,
    host_mem_gb: float | None = None,
    pair_filters: Sequence[tuple[str, str | None, str]] | None = None,
) -> list[dict[str, Any]]:
    """Pair completed ``fast-*`` records against their stock MLX HF non-harness baselines."""
    ok_rows = [r for r in results if isinstance(r, Mapping) and r.get("status") == "ok"]
    filters = STOCK_MLX_PAIR_FILTERS if pair_filters is None else pair_filters
    out: list[dict[str, Any]] = []
    for fast_pkg, backend_filter, stock_pkg in filters:
        fast_cands = [
            r
            for r in ok_rows
            if r.get("package") == fast_pkg
            and (backend_filter is None or (r.get("diagnostics") or {}).get("backend") == backend_filter)
        ]
        stock_cands = [r for r in ok_rows if r.get("package") == stock_pkg]
        for fr in fast_cands:
            f_llg = _extract_llguidance(fr)
            f_pool = _record_doc_pooling(fr)
            matching_stock = [
                sr
                for sr in stock_cands
                if not any(fr.get(k) != sr.get(k) for k in ("category", "benchmark", "n_items"))
                and _record_doc_pooling(sr) == f_pool
            ]
            # Prefer an exact llguidance match ONLY when stock actually has one; otherwise pair
            # cleanly (stock MLX Cat 4 baselines emit llguidance=False while fast-* emits True).
            if f_llg is not None:
                exact_llg = [sr for sr in matching_stock if _extract_llguidance(sr) == f_llg]
                if exact_llg:
                    matching_stock = exact_llg
            for sr in matching_stock:
                f_sc = float(fr.get("objective_score_e2e") or 0.0)
                s_sc = float(sr.get("objective_score_e2e") or 0.0)
                f_eot = float(fr.get("effective_outcome_per_sec") or 0.0)
                s_eot = float(sr.get("effective_outcome_per_sec") or 0.0)
                f_wall = float(fr.get("wall_sec") or 0.0)
                s_wall = float(sr.get("wall_sec") or 0.0)
                f_pk = _peak_mem_gb(fr)
                s_pk = _peak_mem_gb(sr)
                ev = evaluate_promotion_gates(
                    sr,
                    fr,
                    lossless_tolerance=lossless_tolerance,
                    host_mem_gb=host_mem_gb,
                )
                ev_d = ev.to_dict()
                row: dict[str, Any] = {
                    "fast_package": fast_pkg,
                    "fast_config": fr.get("config_label"),
                    "stock_package": stock_pkg,
                    "stock_config": sr.get("config_label"),
                    "category": fr.get("category"),
                    "benchmark": fr.get("benchmark"),
                    "n_items": fr.get("n_items"),
                    "fast_score": round(f_sc, 4),
                    "stock_score": round(s_sc, 4),
                    "delta_score": round(f_sc - s_sc, 4),
                    "se_paired": ev_d.get("se_paired"),
                    "fast_eot": round(f_eot, 3),
                    "stock_eot": round(s_eot, 3),
                    "eot_speedup_x": round(f_eot / max(s_eot, 1e-6), 3) if s_eot > 0 else None,
                    "fast_wall_s": round(f_wall, 2),
                    "stock_wall_s": round(s_wall, 2),
                    "wall_speedup_x": round(s_wall / max(f_wall, 1e-6), 3) if (f_wall > 0 and s_wall > 0) else None,
                    "fast_peak_gb": round(f_pk, 2) if f_pk is not None else None,
                    "stock_peak_gb": round(s_pk, 2) if s_pk is not None else None,
                    "quality_status": ev_d.get("quality_status"),
                    "verdict": ev.verdict,
                    "reasons": list(ev.reasons),
                }
                if f_pool is not None:
                    row["doc_pooling"] = f_pool
                out.append(row)
    return out


__all__ = [
    "_compare_record_key",
    "compare_gauntlet_reports",
    "compare_record_key",
    "compute_stock_mlx_comparisons",
]
