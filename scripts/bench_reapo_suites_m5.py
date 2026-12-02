"""Base M5 & CPU-smoke runner for REAPO-2 (fs-c6fv) and REAPO-3 (fs-uwxb).

Zero top-level MLX imports. Heavy MLX/GPU models are lazily imported solely under
`--mode eval-baseline`, serialized under `/private/tmp/m4_gpu_validation.lock`
honoring both `M4_GPU_LOCK_HELD` and `FAST_SILICON_GPU_LOCK_HELD`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterator, Mapping, Sequence

from fast_shared.reapo_harness import (
    DEFAULT_NW,
    EvalItem,
    PromptSnapshot,
    ReAPOHarness,
    RolloutBudget,
)
from fast_shared.reapo_suites import (
    OptimizerArm,
    build_reapo_optimizer_prompt,
    build_signature_and_baseline,
    build_suite_split_dataset,
    compute_binary_auroc,
    compute_binary_ece,
    compute_effective_max_latency_ratio,
    evaluate_reapo2_keep_gate,
    evaluate_reapo3_keep_gate,
    load_reapo_suite_config,
    make_suite_eval_fn,
    render_suite_prompt,
    score_suite_item,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATHS: dict[str, Path] = {
    "reapo2": REPO_ROOT / "configs" / "reapo" / "reapo2_text_suites.json",
    "reapo3": REPO_ROOT / "configs" / "reapo" / "reapo3_decision_suites.json",
}
DEFAULT_CACHE_DIR = Path("~/.cache/fast-silicon/outcome-benchmarks")
_LOCK_PATH = "/private/tmp/m4_gpu_validation.lock"


@contextmanager
def _gpu_validation_lock() -> Iterator[None]:
    """Serialize heavy GPU workloads via flock while honoring parent GPU-lock env vars."""
    if os.environ.get("M4_GPU_LOCK_HELD") == "1" or os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1":
        yield
        return
    import fcntl

    fd = os.open(_LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        prev_m4 = os.environ.get("M4_GPU_LOCK_HELD")
        prev_fs = os.environ.get("FAST_SILICON_GPU_LOCK_HELD")
        os.environ["M4_GPU_LOCK_HELD"] = "1"
        os.environ["FAST_SILICON_GPU_LOCK_HELD"] = "1"
        try:
            yield
        finally:
            if prev_m4 is None:
                os.environ.pop("M4_GPU_LOCK_HELD", None)
            else:
                os.environ["M4_GPU_LOCK_HELD"] = prev_m4
            if prev_fs is None:
                os.environ.pop("FAST_SILICON_GPU_LOCK_HELD", None)
            else:
                os.environ["FAST_SILICON_GPU_LOCK_HELD"] = prev_fs
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _parse_suite_selection(raw_suites: Sequence[str] | None, cfg: Mapping[str, Any]) -> list[str]:
    available = list((cfg.get("suites") or {}).keys())
    if not raw_suites:
        return available
    selected: list[str] = []
    for chunk in raw_suites:
        for tok in str(chunk).split(","):
            name = tok.strip()
            if name and name not in selected:
                if name not in available:
                    raise ValueError(f"Unknown suite {name!r}; available={available}")
                selected.append(name)
    return selected or available


def _synthetic_records_for_suite(suite_name: str, count: int = 12) -> Any:
    """Build deterministic pure-CPU synthetic records matching hub_loader schemas for smoke validation."""
    if suite_name == "ragtruth":
        rows = []
        for idx in range(count):
            is_faith = (idx % 2) == 0
            # Pair every 2 rows onto a shared reference passage to exercise passage-disjoint grouping.
            grp = idx // 2
            rows.append(
                {
                    "id": f"rt-{idx:03d}",
                    "query": f"Summarize group {grp} report item {idx}.",
                    "context": f"Shared source passage {grp}: total budget is ${100 + grp * 10}.",
                    "output": f"Reported budget is ${100 + grp * 10 if is_faith else 999}.",
                    "task_type": "Summary" if grp % 2 == 0 else "QA",
                    "is_faithful": is_faith,
                }
            )
        return rows

    if suite_name == "reward_bench_2":
        subsets = ("Factuality", "Precise IF", "Math", "Safety", "Focus")
        return [
            {
                "id": f"rb2-{idx:03d}",
                "subset": subsets[idx % len(subsets)],
                "prompt": f"Answer task {idx} concisely.",
                "candidates": [f"cand0-{idx}", f"cand1-{idx}", f"cand2-{idx}", f"cand3-{idx}"],
                "gold_idx": idx % 4,
            }
            for idx in range(count)
        ]

    if suite_name == "banking77":
        labels = ["card_arrival", "card_linking", "pin_change", "balance_not_updated"]
        return {
            "label_names": labels,
            "items": [
                {
                    "id": f"b77-{idx:03d}",
                    "text": f"Query regarding {labels[idx % len(labels)].replace('_', ' ')} #{idx}.",
                    "label_id": idx % len(labels),
                    "label_name": labels[idx % len(labels)],
                }
                for idx in range(count)
            ],
        }

    if suite_name == "clinc_oos":
        in_labels = [("banking", "balance"), ("banking", "transfer"), ("home", "calendar")]
        items = []
        for idx in range(count):
            if idx % 3 == 2:
                items.append(
                    {
                        "id": f"clinc-{idx:03d}",
                        "text": f"Tell me an out of scope riddle #{idx}.",
                        "intent_id": 0,
                        "intent_name": "oos",
                        "domain": "out_of_scope",
                        "is_oos": True,
                    }
                )
            else:
                dom, intent = in_labels[idx % len(in_labels)]
                items.append(
                    {
                        "id": f"clinc-{idx:03d}",
                        "text": f"Check my {intent} status #{idx}.",
                        "intent_id": idx + 1,
                        "intent_name": intent,
                        "domain": dom,
                        "is_oos": False,
                    }
                )
        return {"intent_names": [x[1] for x in in_labels] + ["oos"], "items": items}

    if suite_name == "ifbench_test":
        return [
            {
                "id": f"ifb-{idx:03d}",
                "prompt": f"Include the exact keyword alpha in your response #{idx}.",
                "instruction_id_list": ["keywords:existence"],
                "kwargs": [{"keywords": ["alpha"]}],
                "primary_family": "keywords",
            }
            for idx in range(count)
        ]

    if suite_name == "jsonschemabench":
        schema_str = json.dumps(
            {
                "type": "object",
                "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
                "required": ["name", "count"],
                "additionalProperties": False,
            }
        )
        return [
            {
                "id": f"jsb-{idx:03d}",
                "subset": "Github_hard" if idx % 2 == 0 else "Kubernetes",
                "json_schema": schema_str,
            }
            for idx in range(count)
        ]

    if suite_name == "liquidai_extraction":
        schema_obj = {
            "type": "object",
            "properties": {"vendor": {"type": "string"}, "amount": {"type": "number"}},
            "required": ["vendor", "amount"],
            "additionalProperties": False,
        }
        return [
            {
                "id": f"liq-{idx:03d}",
                "doc_type": "invoice" if idx % 2 == 0 else "receipt",
                "language": "en",
                "document": f"Invoice #{idx // 2}: Vendor ACME-{idx // 2} Amount {10 + idx}.0",
                "schema": schema_obj,
                "extraction": {"vendor": f"ACME-{idx // 2}", "amount": 10 + idx},
            }
            for idx in range(count)
        ]

    raise ValueError(f"Unsupported suite_name={suite_name!r}")


def _smoke_predictor(suite_name: str):
    """Return a deterministic CPU predictor whose v1 snapshot strictly outperforms v0 baseline."""

    def _predict(snapshot: PromptSnapshot, item: EvalItem, rendered: tuple[str, str, str], seed: int) -> Any:
        is_improved = snapshot.version >= 1
        h_bit = int(item.item_id[-1]) % 5 == 0 if item.item_id[-1].isdigit() else False
        hit = is_improved or h_bit

        if suite_name == "ragtruth":
            gold = int(item.reference)
            return {"output": 0.88 if (gold == 1 if hit else gold == 0) else 0.12, "latency_ms": 1.0}
        if suite_name == "reward_bench_2":
            gold = int(item.reference)
            return {"output": gold if hit else ((gold + 1) % 4), "latency_ms": 1.0}
        if suite_name in ("banking77", "clinc_oos"):
            gold = str(item.reference)
            wrong = "oos" if (suite_name == "clinc_oos" and gold != "oos") else "pin_change"
            return {"output": gold if hit else wrong, "latency_ms": 1.0}
        if suite_name == "ifbench_test":
            return {"output": "alpha ready" if hit else "missing token", "latency_ms": 1.0}
        if suite_name == "jsonschemabench":
            return {
                "output": json.dumps({"name": item.item_id, "count": 1}) if hit else '{"name": "only"}',
                "latency_ms": 1.0,
            }
        # liquidai_extraction
        idx_num = int("".join(ch for ch in item.item_id if ch.isdigit()) or "0")
        grp_num = idx_num // 2
        good = {"vendor": f"ACME-{grp_num}", "amount": 10 + idx_num}
        bad = {"vendor": f"ACME-{grp_num}", "amount": -1}
        return {"output": json.dumps(good if hit else bad), "latency_ms": 1.0}

    return _predict


def run_cpu_smoke(cfg: Mapping[str, Any], suites: Sequence[str], *, out_dir: Path | None) -> dict[str, Any]:
    """Run an end-to-end zero-MLX verification of splits, optimizer prompts, CI, and gates."""
    track = str(cfg.get("track") or "reapo3")
    suite_reports: dict[str, Any] = {}
    reapo2_cis: dict[str, Any] = {}
    reapo2_ctrls: dict[str, dict[str, float]] = {}

    for suite_name in suites:
        s_cfg = cfg["suites"][suite_name]
        sig, baseline = build_signature_and_baseline(s_cfg)
        dataset = build_suite_split_dataset(
            suite_name,
            _synthetic_records_for_suite(suite_name, count=24),
            dataset_key=str(s_cfg["dataset_key"]),
            dev_fraction=float(s_cfg.get("dev_fraction", 0.5)),
        )
        max_rounds = int(cfg.get("max_eval_rounds", 25))
        harness = ReAPOHarness(sig, baseline, dataset, budget=RolloutBudget(max_eval_rounds=max_rounds))
        eval_fn = make_suite_eval_fn(suite_name, _smoke_predictor(suite_name))

        dev_v0 = harness.evaluate_split("dev", eval_fn, seed=0)
        worst = harness.inspect_worst_traces(dev_v0.run_id, nw=min(DEFAULT_NW, len(dataset.dev)))
        prompts_by_arm = {
            arm: build_reapo_optimizer_prompt(
                arm,  # type: ignore[arg-type]
                harness.inspect_prompts(),
                dev_v0.to_dict(),
                None if arm == "score_only" else worst.to_dict(),
            )
            for arm in ("sigma_full", "sigma_trimmed", "score_only")
        }

        editable_key = sig.editable_field_names()[0]
        harness.apply_prompt(
            {editable_key: f"{baseline[editable_key]} Emphasize exact verification on edge cases."},
            rationale="cpu-smoke candidate update",
        )
        ci = harness.evaluate_heldout_with_ci(0, 1, eval_fn, seeds=(0, 1, 2), split="test")

        if track == "reapo3":
            gate = evaluate_reapo3_keep_gate(
                ci,
                baseline_ece=0.10,
                candidate_ece=0.05,
                baseline_latency_ms=1.0,
                candidate_latency_ms=1.0,
                baseline_false_alarm_rate=0.40,
                candidate_false_alarm_rate=0.10,
            )
        else:
            reapo2_cis[suite_name] = ci
            delta_pp = float(ci.delta_mean) * 100.0
            reapo2_ctrls[suite_name] = {
                "score_only": round(delta_pp * 0.25, 4),
                "sigma_trimmed": round(delta_pp * 0.50, 4),
            }
            gate = None

        suite_reports[suite_name] = {
            "dataset": dataset.summary(),
            "dev_v0": dev_v0.to_dict(),
            "worst_traces_returned": worst.nw_returned,
            "optimizer_prompt_chars": {k: len(v) for k, v in prompts_by_arm.items()},
            "heldout_ci": ci.to_dict(),
            "gate": gate,
        }

    overall_gate = (
        evaluate_reapo2_keep_gate(reapo2_cis, control_deltas_pp=reapo2_ctrls, eval_rounds_used=8)
        if track == "reapo2"
        else None
    )
    report = {
        "mode": "cpu-smoke",
        "track": track,
        "suites": suite_reports,
        "overall_gate": overall_gate,
    }
    if out_dir is not None:
        _atomic_write_json(out_dir / f"cpu_smoke_{track}.json", report)
    return report


def _load_staged_suite_records(suite_name: str, *, tier: str, cache_dir: Path) -> Any:
    from fast_shared.outcome_eval import hub_loader

    loaders = {
        "ragtruth": hub_loader.load_ragtruth,
        "reward_bench_2": hub_loader.load_reward_bench_2,
        "banking77": hub_loader.load_banking77,
        "clinc_oos": hub_loader.load_clinc_oos,
        "ifbench_test": hub_loader.load_ifbench_test,
        "jsonschemabench": hub_loader.load_jsonschemabench,
        "liquidai_extraction": hub_loader.load_liquidai_extraction,
    }
    fn = loaders[suite_name]
    return fn(tier=tier, cache_dir=cache_dir, local_files_only=True)


def run_stage_splits(
    cfg: Mapping[str, Any],
    suites: Sequence[str],
    *,
    cache_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Load locally staged parquets, persist disjoint ReAPO state JSONs, zero GPU."""
    manifest: dict[str, Any] = {
        "mode": "stage-splits",
        "track": cfg.get("track"),
        "cache_dir": str(cache_dir),
        "suites": {},
    }
    for suite_name in suites:
        s_cfg = cfg["suites"][suite_name]
        sig, baseline = build_signature_and_baseline(s_cfg)
        raw = _load_staged_suite_records(suite_name, tier=str(s_cfg["tier"]), cache_dir=cache_dir)
        dataset = build_suite_split_dataset(
            suite_name,
            raw,
            dataset_key=str(s_cfg["dataset_key"]),
            dev_fraction=float(s_cfg.get("dev_fraction", 0.5)),
        )
        harness = ReAPOHarness(
            sig,
            baseline,
            dataset,
            budget=RolloutBudget(max_eval_rounds=cfg.get("max_eval_rounds")),
        )
        state_path = out_dir / f"{suite_name}_state.json"
        harness.save_state(state_path)
        manifest["suites"][suite_name] = {
            "state_path": str(state_path),
            "tier": s_cfg["tier"],
            "dataset": dataset.summary(),
        }
    _atomic_write_json(out_dir / "staging_manifest.json", manifest)
    return manifest


def _limit_split_dataset(harness: ReAPOHarness, max_items: int | None) -> ReAPOHarness:
    if max_items is None or max_items <= 0:
        return harness
    from fast_shared.reapo_harness import SplitDataset

    dev = harness.dataset.dev[: int(max_items)]
    test = harness.dataset.test[: int(max_items)]
    editable_fields = set(harness.signature.editable_field_names())
    base_snap = harness.snapshots[0]
    limited = ReAPOHarness(
        harness.signature,
        base_snap.values,
        SplitDataset(dev, test),
        budget=harness.budget,
        initial_rationale=base_snap.rationale,
    )
    for snap in harness.snapshots[1:]:
        updates = {k: snap.values[k] for k in snap.values if k in editable_fields}
        if updates:
            limited.apply_prompt(updates, rationale=snap.rationale)
    return limited


def _drop_cached_model(model_cache: dict[str, Any]) -> None:
    if model_cache.get("obj") is None:
        return
    model_cache["kind"] = None
    model_cache["obj"] = None
    gc.collect()
    try:
        import mlx.core as mx

        clear_fn = getattr(mx, "clear_cache", None)
        if callable(clear_fn):
            clear_fn()
    except Exception:
        pass


def _ensure_model(
    model_cache: dict[str, Any],
    *,
    needed_kind: str,
    model_dir: str,
    batch_size: int,
) -> Any:
    if model_cache.get("kind") == needed_kind and model_cache.get("obj") is not None:
        return model_cache["obj"]
    _drop_cached_model(model_cache)
    if needed_kind == "scorer":
        from fast_decision_models.genrm import GenRMScorer

        obj = GenRMScorer(model_dir=model_dir, batch_size=int(batch_size), local_files_only=True)
    elif needed_kind == "engine":
        from fast_qwen3.engine import FastQwen3Engine

        obj = FastQwen3Engine(
            model_dir=model_dir,
            default_mode="auto",
            default_enable_thinking=False,
            local_files_only=True,
            warmup=True,
        )
    else:
        raise ValueError(f"Unknown needed_kind={needed_kind!r}")
    model_cache["kind"] = needed_kind
    model_cache["obj"] = obj
    return obj


def _compute_suite_extra_metrics(
    suite_name: str,
    items: Sequence[EvalItem],
    outputs_by_id: Mapping[str, Mapping[str, Any]],
    *,
    include_confusions: bool,
) -> dict[str, Any]:
    err_counts: Counter[str] = Counter()
    sub_ok: Counter[str] = Counter()
    sub_n: Counter[str] = Counter()
    confusions: Counter[tuple[str, str]] = Counter()
    probs_rag: list[float] = []
    labels_rag: list[int] = []
    oos_gold = 0
    oos_correct = 0
    in_gold = 0
    in_correct = 0

    for it in items:
        raw_out = outputs_by_id[it.item_id]
        sc, _valid, err_cat, trace = score_suite_item(
            suite_name,
            it,
            raw_out.get("output"),
            valid=bool(raw_out.get("valid", True)),
            finish_reason=str(raw_out.get("finish_reason", "stop")),
        )
        if err_cat:
            err_counts[err_cat] += 1

        if suite_name == "ragtruth":
            probs_rag.append(float(raw_out["output"]))
            labels_rag.append(int(it.reference))
        elif suite_name == "reward_bench_2":
            subset = str(it.stratum or it.payload.get("subset") or "unknown")
            sub_n[subset] += 1
            if sc >= 1.0:
                sub_ok[subset] += 1
        elif suite_name == "clinc_oos":
            if str(it.reference) == "oos":
                oos_gold += 1
                if sc >= 1.0:
                    oos_correct += 1
            else:
                in_gold += 1
                if sc >= 1.0:
                    in_correct += 1
        elif suite_name == "banking77" and include_confusions and sc < 1.0:
            gold_lbl = str(trace.get("gold") or it.reference)
            pred_lbl = str(trace.get("pred") or err_cat or "empty")
            confusions[(gold_lbl, pred_lbl)] += 1

    extra: dict[str, Any] = {"error_counts": dict(sorted(err_counts.items()))}
    if suite_name == "ragtruth":
        n_pos = sum(1 for y in labels_rag if y == 1)
        n_neg = len(labels_rag) - n_pos
        extra["ece"] = compute_binary_ece(probs_rag, labels_rag)
        extra["auroc"] = compute_binary_auroc(probs_rag, labels_rag)
        extra["false_alarm_rate"] = round(err_counts.get("false_alarm", 0) / n_pos, 6) if n_pos > 0 else None
        extra["hallucination_miss_rate"] = (
            round(err_counts.get("hallucination_miss", 0) / n_neg, 6) if n_neg > 0 else None
        )
    elif suite_name == "reward_bench_2":
        extra["subset_accuracy"] = {k: round(sub_ok[k] / sub_n[k], 6) for k in sorted(sub_n)}
    elif suite_name == "clinc_oos":
        oos_fp = err_counts.get("oos_false_positive", 0)
        extra["oos_false_positive_rate"] = round(oos_fp / in_gold, 6) if in_gold > 0 else None
        extra["oos_recall"] = round(oos_correct / oos_gold, 6) if oos_gold > 0 else None
        extra["in_scope_accuracy"] = round(in_correct / in_gold, 6) if in_gold > 0 else None
    elif suite_name == "banking77" and include_confusions:
        extra["top_confusions"] = [
            {"gold": g, "pred": p, "count": c} for (g, p), c in confusions.most_common(15)
        ]
    return extra


def _extract_fa_rate(suite_name: str, extra_metrics: Mapping[str, Any]) -> float | None:
    key = "false_alarm_rate" if suite_name == "ragtruth" else ("oos_false_positive_rate" if suite_name == "clinc_oos" else None)
    if key is None or extra_metrics.get(key) is None:
        return None
    return float(extra_metrics[key])


def _evaluate_snapshot_on_split(
    harness: ReAPOHarness,
    suite_name: str,
    *,
    split: str,
    snapshot_version: int,
    seed: int,
    model_dir: str,
    batch_size: int,
    max_tokens: int,
    model_cache: dict[str, Any],
    allow_test_eval: bool,
) -> tuple[Any, dict[str, Any], float]:
    """Run model inference for `snapshot_version` on `split`, compute extra metrics, and record in `harness`."""
    snap = harness.get_snapshot(snapshot_version)
    items = list(harness.dataset.items_for(split))  # type: ignore[arg-type]
    ordered_items = list(items)
    if int(seed) > 0 and len(ordered_items) > 1:
        random.Random(int(seed)).shuffle(ordered_items)
    rendered = [render_suite_prompt(suite_name, snap, it) for it in ordered_items]
    sys_prompt = rendered[0][0]
    user_prompts = [r[1] for r in rendered]
    suffix = rendered[0][2]

    needed_kind = "scorer" if suite_name in ("ragtruth", "reward_bench_2") else "engine"
    model_obj = _ensure_model(
        model_cache,
        needed_kind=needed_kind,
        model_dir=model_dir,
        batch_size=int(batch_size),
    )

    outputs_by_id: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    if needed_kind == "scorer":
        if suite_name == "ragtruth":
            probs = model_obj.score_yes_no_logprob(
                user_prompts,
                system_prompt=sys_prompt,
                verdict_suffix=suffix,
            )
            wall_sec = max(1e-9, time.perf_counter() - t0)
            lat_ms = round((wall_sec * 1000.0) / max(1, len(ordered_items)), 4)
            for it, pr in zip(ordered_items, probs):
                outputs_by_id[it.item_id] = {"output": float(pr), "latency_ms": lat_ms}
        else:
            probs_mat = model_obj.score_choice_logprob(
                user_prompts,
                ("A", "B", "C", "D"),
                system_prompt=sys_prompt,
                verdict_suffix=suffix,
            )
            wall_sec = max(1e-9, time.perf_counter() - t0)
            lat_ms = round((wall_sec * 1000.0) / max(1, len(ordered_items)), 4)
            for it, pvec in zip(ordered_items, probs_mat):
                outputs_by_id[it.item_id] = {"output": list(pvec), "latency_ms": lat_ms}
    else:
        eff_max_tokens = min(int(max_tokens), 64) if suite_name in ("banking77", "clinc_oos") else int(max_tokens)
        batch_res = model_obj.generate_batch(
            user_prompts,
            system_prompt=sys_prompt,
            max_tokens=eff_max_tokens,
            temperature=0.0,
            seed=int(seed),
            batch_size=int(batch_size),
            enable_thinking=False,
        )
        wall_sec = max(1e-9, time.perf_counter() - t0)
        lat_ms = round((wall_sec * 1000.0) / max(1, len(ordered_items)), 4)
        for it, gen_item in zip(ordered_items, batch_res.items):
            outputs_by_id[it.item_id] = {
                "output": gen_item.text,
                "finish_reason": gen_item.finish_reason,
                "latency_ms": lat_ms,
            }

    extra_metrics = _compute_suite_extra_metrics(
        suite_name,
        items,
        outputs_by_id,
        include_confusions=(split == "dev"),
    )
    eval_fn = make_suite_eval_fn(
        suite_name,
        lambda _s, it, _r, _sd: outputs_by_id[it.item_id],
    )
    summary = harness.evaluate_split(
        split,  # type: ignore[arg-type]
        eval_fn,
        seed=int(seed),
        snapshot_version=snapshot_version,
        allow_test_eval=allow_test_eval,
    )
    return summary, extra_metrics, round(wall_sec, 4)


def run_eval_baseline(
    cfg: Mapping[str, Any],
    suites: Sequence[str],
    *,
    cache_dir: Path,
    out_dir: Path,
    model_dir: str | None,
    split: str,
    seed: int,
    resume: bool,
    max_items: int | None,
    batch_size: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Run pinned v0 baseline evaluation on Base M5 / M4 Pro under `_gpu_validation_lock`."""
    results: dict[str, Any] = {
        "mode": "eval-baseline",
        "track": cfg.get("track"),
        "split": split,
        "seed": seed,
        "suites": {},
    }
    eff_model = str(model_dir or cfg.get("default_model") or "")

    # Stage all splits outside GPU lock before touching MLX.
    run_stage_splits(cfg, suites, cache_dir=cache_dir, out_dir=out_dir)

    with _gpu_validation_lock():
        model_cache: dict[str, Any] = {"kind": None, "obj": None}
        try:
            for suite_name in suites:
                ckpt_path = out_dir / f"{suite_name}_baseline_{split}_s{seed}.json"
                if resume and ckpt_path.exists():
                    results["suites"][suite_name] = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    continue

                harness = ReAPOHarness.load_state(out_dir / f"{suite_name}_state.json")
                harness = _limit_split_dataset(harness, max_items)
                n_items = len(harness.dataset.items_for(split))  # type: ignore[arg-type]

                summary, extra_metrics, wall_sec = _evaluate_snapshot_on_split(
                    harness,
                    suite_name,
                    split=split,
                    snapshot_version=0,
                    seed=seed,
                    model_dir=eff_model,
                    batch_size=batch_size,
                    max_tokens=max_tokens,
                    model_cache=model_cache,
                    allow_test_eval=(split == "test"),
                )
                harness.save_state(out_dir / f"{suite_name}_state_eval.json")
                suite_payload: dict[str, Any] = {
                    "suite": suite_name,
                    "model_dir": eff_model,
                    "wall_sec": wall_sec,
                    "latency_ms": round((wall_sec * 1000.0) / max(1, n_items), 4),
                    "summary": summary.to_dict(),
                    "extra_metrics": extra_metrics,
                }
                if split == "dev":
                    worst = harness.inspect_worst_traces(summary.run_id, nw=min(DEFAULT_NW, n_items))
                    suite_payload["worst_traces"] = worst.to_dict()
                _atomic_write_json(ckpt_path, suite_payload)
                results["suites"][suite_name] = suite_payload
        finally:
            _drop_cached_model(model_cache)

    _atomic_write_json(out_dir / f"baseline_summary_{split}_s{seed}.json", results)
    return results


def _load_candidate_specs(candidate_json: Path, suites: Sequence[str]) -> dict[str, dict[str, Any]]:
    raw = json.loads(Path(candidate_json).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in {candidate_json}")
    missing = [s for s in suites if s not in raw]
    if missing:
        raise ValueError(f"Missing candidate entries in {candidate_json} for suites={missing}")
    specs: dict[str, dict[str, Any]] = {}
    for suite_name in suites:
        entry = raw[suite_name]
        if not isinstance(entry, Mapping) or not isinstance(entry.get("updates"), Mapping) or not entry["updates"]:
            raise ValueError(f"Candidate entry for {suite_name!r} must provide non-empty 'updates' mapping")
        specs[suite_name] = {
            "rationale": str(entry.get("rationale") or f"candidate update for {suite_name}"),
            "updates": {str(k): str(v) for k, v in entry["updates"].items()},
        }
    return specs


def run_eval_candidate(
    cfg: Mapping[str, Any],
    suites: Sequence[str],
    *,
    out_dir: Path,
    candidate_json: Path,
    tag: str,
    model_dir: str | None,
    seed: int,
    resume: bool,
    max_items: int | None,
    batch_size: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Evaluate proposed candidate prompt updates strictly on `dev` against saved `v0` dev baseline."""
    cand_specs = _load_candidate_specs(candidate_json, suites)
    eff_model = str(model_dir or cfg.get("default_model") or "")
    results: dict[str, Any] = {
        "mode": "eval-candidate",
        "track": cfg.get("track"),
        "tag": tag,
        "split": "dev",
        "seed": seed,
        "suites": {},
    }

    with _gpu_validation_lock():
        model_cache: dict[str, Any] = {"kind": None, "obj": None}
        try:
            for suite_name in suites:
                ckpt_path = out_dir / f"{suite_name}_cand_{tag}_dev_s{seed}.json"
                if resume and ckpt_path.exists():
                    results["suites"][suite_name] = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    continue

                harness = ReAPOHarness.load_state(out_dir / f"{suite_name}_state.json")
                harness = _limit_split_dataset(harness, max_items)
                spec = cand_specs[suite_name]
                cand_snap = harness.apply_prompt(spec["updates"], rationale=spec["rationale"])
                n_items = len(harness.dataset.dev)

                summary, extra_metrics, wall_sec = _evaluate_snapshot_on_split(
                    harness,
                    suite_name,
                    split="dev",
                    snapshot_version=cand_snap.version,
                    seed=seed,
                    model_dir=eff_model,
                    batch_size=batch_size,
                    max_tokens=max_tokens,
                    model_cache=model_cache,
                    allow_test_eval=False,
                )
                worst = harness.inspect_worst_traces(summary.run_id, nw=min(DEFAULT_NW, n_items))

                base_path = out_dir / f"{suite_name}_baseline_dev_s0.json"
                comparison: dict[str, Any] = {}
                if base_path.exists():
                    base_rep = json.loads(base_path.read_text(encoding="utf-8"))
                    base_score = float(base_rep["summary"]["effective_mean_score"])
                    cand_score = float(summary.effective_mean_score)
                    comparison["delta_pp"] = round((cand_score - base_score) * 100.0, 4)

                    base_extra = base_rep.get("extra_metrics") or {}
                    if base_extra.get("ece") is not None and extra_metrics.get("ece") is not None:
                        comparison["ece_delta"] = round(float(extra_metrics["ece"]) - float(base_extra["ece"]), 6)
                    if base_extra.get("auroc") is not None and extra_metrics.get("auroc") is not None:
                        comparison["auroc_delta"] = round(float(extra_metrics["auroc"]) - float(base_extra["auroc"]), 6)
                    base_fa = _extract_fa_rate(suite_name, base_extra)
                    cand_fa = _extract_fa_rate(suite_name, extra_metrics)
                    if base_fa is not None and cand_fa is not None and base_fa > 0.0:
                        comparison["fa_reduction_pct"] = round(((base_fa - cand_fa) / base_fa) * 100.0, 4)
                    gate_cfg = cfg.get("gate") or {}
                    eff_max_lat = compute_effective_max_latency_ratio(
                        comparison["delta_pp"],
                        max_latency_ratio=float(gate_cfg.get("max_latency_ratio", 1.02)),
                        latency_allowance_per_pp=float(gate_cfg.get("latency_allowance_per_pp", 0.01)),
                        max_latency_ratio_cap=float(gate_cfg.get("max_latency_ratio_cap", 1.15)),
                    )
                    comparison["effective_max_latency_ratio"] = round(eff_max_lat, 6)
                    base_wall = float(base_rep.get("wall_sec") or 0.0)
                    if base_wall > 0.0:
                        raw_lat_ratio = wall_sec / base_wall
                        comparison["latency_ratio"] = round(raw_lat_ratio, 4)
                        comparison["latency_within_gate"] = bool(raw_lat_ratio <= eff_max_lat + 1e-12)

                suite_payload = {
                    "suite": suite_name,
                    "tag": tag,
                    "model_dir": eff_model,
                    "rationale": spec["rationale"],
                    "snapshot": cand_snap.to_dict(),
                    "wall_sec": wall_sec,
                    "latency_ms": round((wall_sec * 1000.0) / max(1, n_items), 4),
                    "summary": summary.to_dict(),
                    "extra_metrics": extra_metrics,
                    "vs_baseline_dev": comparison,
                    "worst_traces": worst.to_dict(),
                }
                _atomic_write_json(ckpt_path, suite_payload)
                results["suites"][suite_name] = suite_payload
        finally:
            _drop_cached_model(model_cache)

    _atomic_write_json(out_dir / f"cand_{tag}_summary_dev_s{seed}.json", results)
    return results


def _mean_opt(values: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return round(sum(clean) / float(len(clean)), 6)


def run_confirm_test(
    cfg: Mapping[str, Any],
    suites: Sequence[str],
    *,
    out_dir: Path,
    candidate_json: Path,
    tag: str,
    runs: int,
    model_dir: str | None,
    resume: bool,
    max_items: int | None,
    batch_size: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Run interleaved multi-seed paired `v0` vs `v1` evaluation on held-out `test` and check REAPO-3 gate."""
    cand_specs = _load_candidate_specs(candidate_json, suites)
    eff_model = str(model_dir or cfg.get("default_model") or "")
    seeds = tuple(range(int(runs)))
    gate_cfg = cfg.get("gate") or {}
    min_runs = int(cfg.get("min_runs", 3))
    results: dict[str, Any] = {
        "mode": "confirm-test",
        "track": cfg.get("track"),
        "tag": tag,
        "split": "test",
        "runs": int(runs),
        "suites": {},
    }

    with _gpu_validation_lock():
        model_cache: dict[str, Any] = {"kind": None, "obj": None}
        try:
            for suite_name in suites:
                ckpt_path = out_dir / f"{suite_name}_confirm_{tag}.json"
                if resume and ckpt_path.exists():
                    results["suites"][suite_name] = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    continue

                harness = ReAPOHarness.load_state(out_dir / f"{suite_name}_state.json")
                harness = _limit_split_dataset(harness, max_items)
                spec = cand_specs[suite_name]
                cand_snap = harness.apply_prompt(spec["updates"], rationale=spec["rationale"])
                n_test = len(harness.dataset.test)

                base_run_ids: list[str] = []
                cand_run_ids: list[str] = []
                base_walls: list[float] = []
                cand_walls: list[float] = []
                base_extras: list[dict[str, Any]] = []
                cand_extras: list[dict[str, Any]] = []

                for run_idx, s_val in enumerate(seeds):
                    order = (0, cand_snap.version) if (run_idx % 2 == 0) else (cand_snap.version, 0)
                    run_records: dict[int, tuple[Any, dict[str, Any], float]] = {}
                    for snap_ver in order:
                        run_records[snap_ver] = _evaluate_snapshot_on_split(
                            harness,
                            suite_name,
                            split="test",
                            snapshot_version=snap_ver,
                            seed=s_val,
                            model_dir=eff_model,
                            batch_size=batch_size,
                            max_tokens=max_tokens,
                            model_cache=model_cache,
                            allow_test_eval=True,
                        )
                    b_sum, b_ext, b_wall = run_records[0]
                    c_sum, c_ext, c_wall = run_records[cand_snap.version]
                    base_run_ids.append(b_sum.run_id)
                    cand_run_ids.append(c_sum.run_id)
                    base_walls.append(b_wall)
                    cand_walls.append(c_wall)
                    base_extras.append(b_ext)
                    cand_extras.append(c_ext)

                ci = harness.compute_paired_ci_from_runs(
                    base_run_ids,
                    cand_run_ids,
                    min_runs=min_runs,
                    bootstrap_mode="hierarchical",
                )
                mean_base_ece = _mean_opt([e.get("ece") for e in base_extras])
                mean_cand_ece = _mean_opt([e.get("ece") for e in cand_extras])
                mean_base_auroc = _mean_opt([e.get("auroc") for e in base_extras])
                mean_cand_auroc = _mean_opt([e.get("auroc") for e in cand_extras])
                mean_base_fa = _mean_opt([_extract_fa_rate(suite_name, e) for e in base_extras])
                mean_cand_fa = _mean_opt([_extract_fa_rate(suite_name, e) for e in cand_extras])
                mean_base_wall = round(sum(base_walls) / float(len(base_walls)), 4)
                mean_cand_wall = round(sum(cand_walls) / float(len(cand_walls)), 4)
                mean_base_lat_ms = (mean_base_wall * 1000.0) / max(1, n_test)
                mean_cand_lat_ms = (mean_cand_wall * 1000.0) / max(1, n_test)

                gate = evaluate_reapo3_keep_gate(
                    ci,
                    baseline_ece=mean_base_ece,
                    candidate_ece=mean_cand_ece,
                    baseline_latency_ms=mean_base_lat_ms,
                    candidate_latency_ms=mean_cand_lat_ms,
                    baseline_false_alarm_rate=mean_base_fa,
                    candidate_false_alarm_rate=mean_cand_fa,
                    min_delta_pp=float(gate_cfg.get("min_delta_pp", 1.5)),
                    min_false_alarm_reduction_pct=float(gate_cfg.get("min_false_alarm_reduction_pct", 15.0)),
                    max_ece_regression=float(gate_cfg.get("max_ece_regression", 0.0)),
                    max_latency_ratio=float(gate_cfg.get("max_latency_ratio", 1.02)),
                    latency_allowance_per_pp=float(gate_cfg.get("latency_allowance_per_pp", 0.01)),
                    max_latency_ratio_cap=float(gate_cfg.get("max_latency_ratio_cap", 1.15)),
                    min_runs=min_runs,
                )

                suite_payload = {
                    "suite": suite_name,
                    "tag": tag,
                    "model_dir": eff_model,
                    "rationale": spec["rationale"],
                    "n_test": n_test,
                    "paired_ci": ci.to_dict(),
                    "aggregates": {
                        "baseline_wall_sec_mean": mean_base_wall,
                        "candidate_wall_sec_mean": mean_cand_wall,
                        "baseline_ece_mean": mean_base_ece,
                        "candidate_ece_mean": mean_cand_ece,
                        "baseline_auroc_mean": mean_base_auroc,
                        "candidate_auroc_mean": mean_cand_auroc,
                        "baseline_false_alarm_rate_mean": mean_base_fa,
                        "candidate_false_alarm_rate_mean": mean_cand_fa,
                    },
                    "gate": gate,
                }
                _atomic_write_json(ckpt_path, suite_payload)
                results["suites"][suite_name] = suite_payload
        finally:
            _drop_cached_model(model_cache)

    _atomic_write_json(out_dir / f"confirm_test_{tag}_summary.json", results)
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="REAPO-2 / REAPO-3 suite harness and Base M5 runner.")
    p.add_argument("--track", required=True, choices=("reapo2", "reapo3"))
    p.add_argument(
        "--mode",
        default="cpu-smoke",
        choices=("cpu-smoke", "stage-splits", "eval-baseline", "eval-candidate", "confirm-test"),
    )
    p.add_argument("--suites", nargs="*", default=None, help="Optional subset of suites to run")
    p.add_argument("--config", type=Path, default=None, help="Override REAPO JSON suite config path")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--candidate-json", type=Path, default=None, help="Candidate prompt JSON for eval-candidate / confirm-test")
    p.add_argument("--tag", default="cand", help="Candidate tag for checkpoint filenames")
    p.add_argument("--runs", type=int, default=3, help="Number of paired seeds for --mode confirm-test")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--split", default="dev", choices=("dev", "test"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=1024)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg_path = args.config if args.config is not None else DEFAULT_CONFIG_PATHS[args.track]
    cfg = load_reapo_suite_config(cfg_path)
    suites = _parse_suite_selection(args.suites, cfg)
    cache_dir = Path(args.cache_dir).expanduser()

    if args.mode == "cpu-smoke":
        out = run_cpu_smoke(cfg, suites, out_dir=args.out_dir)
    elif args.mode == "stage-splits":
        if args.out_dir is None:
            parser.error("--out-dir is required for --mode stage-splits")
        out = run_stage_splits(cfg, suites, cache_dir=cache_dir, out_dir=args.out_dir)
    elif args.mode == "eval-baseline":
        if args.out_dir is None:
            parser.error("--out-dir is required for --mode eval-baseline")
        out = run_eval_baseline(
            cfg,
            suites,
            cache_dir=cache_dir,
            out_dir=args.out_dir,
            model_dir=args.model_dir,
            split=args.split,
            seed=args.seed,
            resume=bool(args.resume),
            max_items=args.max_items,
            batch_size=int(args.batch_size),
            max_tokens=int(args.max_tokens),
        )
    elif args.mode == "eval-candidate":
        if args.out_dir is None or args.candidate_json is None:
            parser.error("--out-dir and --candidate-json are required for --mode eval-candidate")
        if args.suites is None:
            cand_raw = json.loads(Path(args.candidate_json).read_text(encoding="utf-8"))
            suites = [s for s in suites if s in cand_raw]
            if not suites:
                parser.error(f"No matching suites found in {args.candidate_json}")
        out = run_eval_candidate(
            cfg,
            suites,
            out_dir=args.out_dir,
            candidate_json=args.candidate_json,
            tag=str(args.tag),
            model_dir=args.model_dir,
            seed=args.seed,
            resume=bool(args.resume),
            max_items=args.max_items,
            batch_size=int(args.batch_size),
            max_tokens=int(args.max_tokens),
        )
    else:
        if args.out_dir is None or args.candidate_json is None:
            parser.error("--out-dir and --candidate-json are required for --mode confirm-test")
        if args.suites is None:
            cand_raw = json.loads(Path(args.candidate_json).read_text(encoding="utf-8"))
            suites = [s for s in suites if s in cand_raw]
            if not suites:
                parser.error(f"No matching suites found in {args.candidate_json}")
        out = run_confirm_test(
            cfg,
            suites,
            out_dir=args.out_dir,
            candidate_json=args.candidate_json,
            tag=str(args.tag),
            runs=int(args.runs),
            model_dir=args.model_dir,
            resume=bool(args.resume),
            max_items=args.max_items,
            batch_size=int(args.batch_size),
            max_tokens=int(args.max_tokens),
        )

    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
