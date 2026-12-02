"""Base M5 & CPU-smoke runner for REAPO-2 (fs-c6fv) and REAPO-3 (fs-uwxb).

Zero top-level MLX imports. Heavy MLX/GPU models are lazily imported solely under
`--mode eval-baseline`, serialized under `/private/tmp/m4_gpu_validation.lock`
honoring both `M4_GPU_LOCK_HELD` and `FAST_SILICON_GPU_LOCK_HELD`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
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
    compute_binary_ece,
    evaluate_reapo2_keep_gate,
    evaluate_reapo3_keep_gate,
    load_reapo_suite_config,
    make_suite_eval_fn,
    render_suite_prompt,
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
    return ReAPOHarness(
        harness.signature,
        harness.active_snapshot.values,
        SplitDataset(dev, test),
        budget=harness.budget,
    )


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
    """Run pinned v0 baseline evaluation on Base M5 under `_gpu_validation_lock`."""
    results: dict[str, Any] = {"mode": "eval-baseline", "track": cfg.get("track"), "split": split, "seed": seed, "suites": {}}
    eff_model = model_dir or cfg.get("default_model")

    # Stage all splits outside GPU lock before touching MLX.
    run_stage_splits(cfg, suites, cache_dir=cache_dir, out_dir=out_dir)

    with _gpu_validation_lock():
        from fast_decision_models.genrm import GenRMScorer
        from fast_qwen3.engine import FastQwen3Engine

        scorer: GenRMScorer | None = None
        engine: FastQwen3Engine | None = None

        for suite_name in suites:
            ckpt_path = out_dir / f"{suite_name}_baseline_{split}_s{seed}.json"
            if resume and ckpt_path.exists():
                results["suites"][suite_name] = json.loads(ckpt_path.read_text(encoding="utf-8"))
                continue

            harness = ReAPOHarness.load_state(out_dir / f"{suite_name}_state.json")
            harness = _limit_split_dataset(harness, max_items)
            items = harness.dataset.items_for(split)  # type: ignore[arg-type]
            snap = harness.active_snapshot
            rendered = [render_suite_prompt(suite_name, snap, it) for it in items]

            t0 = time.perf_counter()
            outputs_by_id: dict[str, Any] = {}
            extra_metrics: dict[str, Any] = {}

            if suite_name in ("ragtruth", "reward_bench_2"):
                if scorer is None:
                    scorer = GenRMScorer(model_dir=eff_model, local_files_only=True)
                sys_prompt = rendered[0][0]
                user_prompts = [r[1] for r in rendered]
                suffix = rendered[0][2]
                if suite_name == "ragtruth":
                    probs = scorer.score_yes_no_logprob(user_prompts, system_prompt=sys_prompt, verdict_suffix=suffix)
                    labels = [int(it.reference) for it in items]
                    extra_metrics["ece"] = compute_binary_ece(probs, labels)
                    for it, pr in zip(items, probs):
                        outputs_by_id[it.item_id] = {"output": float(pr), "latency_ms": 0.0}
                else:
                    probs_mat = scorer.score_choice_logprob(
                        user_prompts,
                        ("A", "B", "C", "D"),
                        system_prompt=sys_prompt,
                        verdict_suffix=suffix,
                    )
                    for it, pvec in zip(items, probs_mat):
                        outputs_by_id[it.item_id] = {"output": list(pvec), "latency_ms": 0.0}
            else:
                if engine is None:
                    engine = FastQwen3Engine(
                        model_dir=eff_model,
                        default_mode="auto",
                        default_enable_thinking=False,
                        local_files_only=True,
                        warmup=True,
                    )
                sys_prompt = rendered[0][0]
                user_prompts = [r[1] for r in rendered]
                batch_res = engine.generate_batch(
                    user_prompts,
                    system_prompt=sys_prompt,
                    max_tokens=int(max_tokens),
                    temperature=0.0,
                    seed=int(seed),
                    batch_size=int(batch_size),
                    enable_thinking=False,
                )
                for it, gen_item in zip(items, batch_res.items):
                    outputs_by_id[it.item_id] = {
                        "output": gen_item.text,
                        "finish_reason": gen_item.finish_reason,
                        "latency_ms": 0.0,
                    }

            eval_fn = make_suite_eval_fn(
                suite_name,
                lambda _s, it, _r, _sd: outputs_by_id[it.item_id],
            )
            summary = harness.evaluate_split(
                split,  # type: ignore[arg-type]
                eval_fn,
                seed=int(seed),
                allow_test_eval=(split == "test"),
            )
            harness.save_state(out_dir / f"{suite_name}_state_eval.json")
            suite_payload = {
                "suite": suite_name,
                "model_dir": str(eff_model),
                "wall_sec": round(time.perf_counter() - t0, 3),
                "summary": summary.to_dict(),
                "extra_metrics": extra_metrics,
            }
            if split == "dev":
                worst = harness.inspect_worst_traces(summary.run_id, nw=min(DEFAULT_NW, len(items)))
                suite_payload["worst_traces"] = worst.to_dict()
            _atomic_write_json(ckpt_path, suite_payload)
            results["suites"][suite_name] = suite_payload

    _atomic_write_json(out_dir / f"baseline_summary_{split}_s{seed}.json", results)
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="REAPO-2 / REAPO-3 suite harness and Base M5 runner.")
    p.add_argument("--track", required=True, choices=("reapo2", "reapo3"))
    p.add_argument("--mode", default="cpu-smoke", choices=("cpu-smoke", "stage-splits", "eval-baseline"))
    p.add_argument("--suites", nargs="*", default=None, help="Optional subset of suites to run")
    p.add_argument("--config", type=Path, default=None, help="Override REAPO JSON suite config path")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out-dir", type=Path, default=None)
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
    else:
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

    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
