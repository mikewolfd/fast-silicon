"""Thin pure-CPU CLI for the ReAPO prompt-optimization evaluation harness.

Exposes the 5 ReAPO Section 3.2 tool primitives as stateful JSON subcommands
with zero DSPy, GEPA, or MLX dependencies:
  - init:         initialize harness state from signature, prompts, and dataset
  - inspect:      inspect prompt signature, editable fields, active snapshot, history
  - apply:        apply editable prompt updates on dev (immutable snapshot append)
  - rollback:     rollback to a prior prompt version on dev (immutable log append)
  - eval:         run deterministic dev or held-out test evaluation
  - worst-traces: inspect Nw=15 worst-scoring dev cases + error breakdown
  - ci:           compute multi-run paired bootstrap 95% CI across >= 3 seeds
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Mapping

from fast_shared.reapo_harness import (
    DEFAULT_BOOTSTRAP_REPS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_MIN_RUNS,
    DEFAULT_NW,
    EvalItem,
    ItemEvalFn,
    ItemEvaluation,
    PromptSignature,
    PromptSnapshot,
    ReAPOHarness,
    RolloutBudget,
    RolloutBudgetExceededError,
    SplitDataset,
    SplitIsolationError,
    build_deterministic_split,
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_no, raw in enumerate(stream, start=1):
            text = raw.strip()
            if not text:
                continue
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object, got {type(obj).__name__}")
            rows.append(obj)
    return rows


def _score_exact_match(output: Any, reference: Any) -> tuple[float, str]:
    pred_s = "" if output is None else str(output).strip()
    ref_s = "" if reference is None else str(reference).strip()
    if pred_s == ref_s:
        return 1.0, ""
    return 0.0, "exact_match_mismatch"


def _score_json_key_f1(output: Any, reference: Any) -> tuple[float, str]:
    pred_obj = output
    if isinstance(pred_obj, str):
        try:
            pred_obj = json.loads(pred_obj)
        except json.JSONDecodeError:
            return 0.0, "json_parse_error"
    if not isinstance(pred_obj, Mapping) or not isinstance(reference, Mapping):
        return 0.0, "schema_type_mismatch"
    ref_items = {(str(k), json.dumps(v, sort_keys=True, ensure_ascii=True)) for k, v in reference.items()}
    pred_items = {(str(k), json.dumps(v, sort_keys=True, ensure_ascii=True)) for k, v in pred_obj.items()}
    if not ref_items and not pred_items:
        return 1.0, ""
    if not ref_items or not pred_items:
        return 0.0, "empty_extraction"
    tp = len(ref_items & pred_items)
    if tp == 0:
        return 0.0, "field_value_mismatch"
    precision = tp / len(pred_items)
    recall = tp / len(ref_items)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return f1, "" if f1 >= 1.0 else "partial_field_match"


_BUILTIN_SCORERS: dict[str, Callable[[Any, Any], tuple[float, str]]] = {
    "exact_match": _score_exact_match,
    "json_key_f1": _score_json_key_f1,
}


def _load_callable_evaluator(spec: str) -> ItemEvalFn:
    if ":" not in spec:
        raise ValueError(f"Callable evaluator must use 'module.path:func_name' format, got {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    if not mod_name or not attr_name:
        raise ValueError(f"Invalid callable evaluator spec {spec!r}")
    module = importlib.import_module(mod_name)
    fn = getattr(module, attr_name)
    if not callable(fn):
        raise TypeError(f"Resolved evaluator {spec!r} is not callable")
    return fn


def _build_predictions_eval_fn(
    predictions_path: Path,
    *,
    scorer_name: str | None = None,
) -> ItemEvalFn:
    rows = _read_jsonl(predictions_path)
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = str(row.get("item_id", row.get("id", ""))).strip()
        if not item_id:
            raise ValueError(f"Prediction row in {predictions_path} missing item_id")
        if item_id in by_id:
            raise ValueError(f"Duplicate prediction item_id={item_id!r} in {predictions_path}")
        by_id[item_id] = row

    scorer = _BUILTIN_SCORERS.get(scorer_name) if scorer_name else None
    if scorer_name is not None and scorer is None:
        raise ValueError(
            f"Unsupported scorer={scorer_name!r} with --predictions; choose from {sorted(_BUILTIN_SCORERS)}"
        )

    def _eval_from_predictions(snapshot: PromptSnapshot, item: EvalItem, seed: int) -> ItemEvaluation:
        if item.item_id not in by_id:
            raise ValueError(f"Predictions file {predictions_path} is missing item_id={item.item_id!r}")
        rec = by_id[item.item_id]
        valid = bool(rec.get("valid", True))
        output = rec.get("output")
        error_category = str(rec.get("error_category", ""))
        if "score" in rec and rec["score"] is not None:
            score = float(rec["score"])
        elif scorer is not None:
            score, auto_err = scorer(output, item.reference)
            if not error_category:
                error_category = auto_err
        else:
            raise ValueError(
                f"Prediction row for item_id={item.item_id!r} has no 'score' and no --evaluator scorer was provided"
            )
        trace = dict(rec.get("trace") or {})
        trace.setdefault("snapshot_id", snapshot.snapshot_id)
        return ItemEvaluation(
            item_id=item.item_id,
            split=item.split,
            score=score,
            valid=valid,
            output=output,
            error_category=error_category,
            trace=trace,
            latency_ms=float(rec.get("latency_ms", 0.0)),
            seed=seed,
        )

    return _eval_from_predictions


def _build_builtin_eval_fn(scorer_name: str) -> ItemEvalFn:
    scorer = _BUILTIN_SCORERS[scorer_name]

    def _eval_builtin(snapshot: PromptSnapshot, item: EvalItem, seed: int) -> ItemEvaluation:
        output = item.payload.get("prediction")
        valid = bool(item.payload.get("valid", True))
        score, err_cat = scorer(output, item.reference)
        return ItemEvaluation(
            item_id=item.item_id,
            split=item.split,
            score=score,
            valid=valid,
            output=output,
            error_category=err_cat,
            trace={"snapshot_id": snapshot.snapshot_id, "evaluator": scorer_name},
            seed=seed,
        )

    return _eval_builtin


def _parse_field_updates(field_args: list[str] | None, updates_json: Path | None) -> dict[str, str]:
    updates: dict[str, str] = {}
    if updates_json is not None:
        raw = _read_json(updates_json)
        if not isinstance(raw, dict):
            raise ValueError("--updates-json must contain a JSON object mapping field names to strings")
        for k, v in raw.items():
            updates[str(k)] = str(v)
    for item in field_args or []:
        if "=" not in item:
            raise ValueError(f"--field argument must be KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        updates[k.strip()] = v
    return updates


def _cmd_init(args: argparse.Namespace) -> dict[str, Any]:
    sig = PromptSignature.from_dict(_read_json(args.signature))
    init_vals = _read_json(args.initial_values)
    if not isinstance(init_vals, dict):
        raise ValueError("--initial-values must be a JSON object")

    if args.dataset is not None:
        raw_rows = _read_jsonl(args.dataset)
        dataset = build_deterministic_split(
            raw_rows,
            dataset_key=args.dataset_key,
            dev_fraction=args.dev_fraction,
        )
    else:
        if args.dev_jsonl is None or args.test_jsonl is None:
            raise ValueError("Provide either --dataset or both --dev-jsonl and --test-jsonl")
        dev_items = [
            EvalItem.from_dict({**row, "split": row.get("split", "dev")})
            for row in _read_jsonl(args.dev_jsonl)
        ]
        test_items = [
            EvalItem.from_dict({**row, "split": row.get("split", "test")})
            for row in _read_jsonl(args.test_jsonl)
        ]
        dataset = SplitDataset(dev_items, test_items)

    budget = RolloutBudget(
        max_rollouts=args.max_rollouts,
        max_eval_rounds=args.max_eval_rounds,
    )
    harness = ReAPOHarness(
        sig,
        init_vals,
        dataset,
        budget=budget,
        initial_rationale=args.rationale,
    )
    harness.save_state(args.state)
    return {
        "status": "initialized",
        "state": str(args.state),
        "inspection": harness.inspect_prompts(),
    }


def _cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    harness = ReAPOHarness.load_state(args.state)
    out = harness.inspect_prompts()
    if args.diff is not None:
        v_a, v_b = args.diff
        out["diff"] = {
            "from_version": v_a,
            "to_version": v_b,
            "changes": harness.diff_snapshots(v_a, v_b),
        }
    return out


def _cmd_apply(args: argparse.Namespace) -> dict[str, Any]:
    harness = ReAPOHarness.load_state(args.state)
    updates = _parse_field_updates(args.field, args.updates_json)
    snap = harness.apply_prompt(updates, rationale=args.rationale, target_split=args.split)
    harness.save_state(args.state)
    return {
        "status": "applied",
        "snapshot": snap.to_dict(),
    }


def _cmd_rollback(args: argparse.Namespace) -> dict[str, Any]:
    harness = ReAPOHarness.load_state(args.state)
    snap = harness.rollback_prompt(args.version, rationale=args.rationale, target_split=args.split)
    harness.save_state(args.state)
    return {
        "status": "rolled_back",
        "snapshot": snap.to_dict(),
    }


def _cmd_eval(args: argparse.Namespace) -> dict[str, Any]:
    harness = ReAPOHarness.load_state(args.state)
    if args.predictions is not None:
        eval_fn = _build_predictions_eval_fn(args.predictions, scorer_name=args.evaluator)
    elif args.evaluator in _BUILTIN_SCORERS:
        eval_fn = _build_builtin_eval_fn(args.evaluator)
    elif args.evaluator is not None:
        eval_fn = _load_callable_evaluator(args.evaluator)
    else:
        raise ValueError("Provide --predictions or --evaluator")

    summary = harness.evaluate_split(
        args.split,
        eval_fn,
        seed=args.seed,
        snapshot_version=args.version,
        allow_test_eval=args.allow_test_eval,
    )
    harness.save_state(args.state)
    return {
        "status": "evaluated",
        "run": summary.to_dict(),
        "budget": harness.budget.to_dict(),
    }


def _cmd_worst_traces(args: argparse.Namespace) -> dict[str, Any]:
    harness = ReAPOHarness.load_state(args.state)
    report = harness.inspect_worst_traces(
        args.run_id,
        nw=args.nw,
        strict_nw_guard=args.strict_nw_guard,
        include_perfect=args.include_perfect,
        split=args.split,
    )
    return report.to_dict()


def _cmd_ci(args: argparse.Namespace) -> dict[str, Any]:
    harness = ReAPOHarness.load_state(args.state)
    if args.baseline_run_ids and args.candidate_run_ids:
        base_ids = [s.strip() for s in args.baseline_run_ids.split(",") if s.strip()]
        cand_ids = [s.strip() for s in args.candidate_run_ids.split(",") if s.strip()]
        ci = harness.compute_paired_ci_from_runs(
            base_ids,
            cand_ids,
            alpha=args.alpha,
            n_bootstrap=args.bootstrap_reps,
            bootstrap_seed=args.bootstrap_seed,
            min_runs=args.min_runs,
            bootstrap_mode=args.bootstrap_mode,
        )
        return {
            "paired_ci": ci.to_dict(),
            "budget": harness.budget.to_dict(),
        }

    if args.baseline_version is None or args.candidate_version is None or args.evaluator is None:
        raise ValueError(
            "Provide either --baseline-run-ids/--candidate-run-ids OR "
            "--baseline-version, --candidate-version, and --evaluator"
        )
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_fn = (
        _build_builtin_eval_fn(args.evaluator)
        if args.evaluator in _BUILTIN_SCORERS
        else _load_callable_evaluator(args.evaluator)
    )
    ci = harness.evaluate_heldout_with_ci(
        args.baseline_version,
        args.candidate_version,
        eval_fn,
        seeds=seeds,
        split=args.split,
        alpha=args.alpha,
        n_bootstrap=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        min_runs=args.min_runs,
        bootstrap_mode=args.bootstrap_mode,
    )
    harness.save_state(args.state)
    return {
        "paired_ci": ci.to_dict(),
        "budget": harness.budget.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pure-CPU ReAPO prompt-optimization evaluation CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize ReAPO harness state JSON")
    p_init.add_argument("--state", type=Path, required=True)
    p_init.add_argument("--signature", type=Path, required=True)
    p_init.add_argument("--initial-values", type=Path, required=True)
    p_init.add_argument("--dataset", type=Path, default=None)
    p_init.add_argument("--dataset-key", default="reapo-dataset")
    p_init.add_argument("--dev-fraction", type=float, default=0.5)
    p_init.add_argument("--dev-jsonl", type=Path, default=None)
    p_init.add_argument("--test-jsonl", type=Path, default=None)
    p_init.add_argument("--max-rollouts", type=int, default=None)
    p_init.add_argument("--max-eval-rounds", type=int, default=None)
    p_init.add_argument("--rationale", default="initial baseline prompt")

    p_ins = sub.add_parser("inspect", help="Primitive 1: inspect prompt signature, active snapshot, and history")
    p_ins.add_argument("--state", type=Path, required=True)
    p_ins.add_argument("--diff", type=int, nargs=2, metavar=("V_A", "V_B"), default=None)

    p_app = sub.add_parser("apply", help="Primitive 2a: apply editable prompt updates on dev")
    p_app.add_argument("--state", type=Path, required=True)
    p_app.add_argument("--field", action="append", default=None, help="Editable field update in KEY=VALUE form")
    p_app.add_argument("--updates-json", type=Path, default=None)
    p_app.add_argument("--rationale", default="")
    p_app.add_argument("--split", default="dev", choices=("dev", "test"))

    p_rb = sub.add_parser("rollback", help="Primitive 2b: rollback to an earlier prompt snapshot on dev")
    p_rb.add_argument("--state", type=Path, required=True)
    p_rb.add_argument("--version", type=int, required=True)
    p_rb.add_argument("--rationale", default="")
    p_rb.add_argument("--split", default="dev", choices=("dev", "test"))

    p_ev = sub.add_parser("eval", help="Primitive 3: run deterministic dev or held-out test evaluation")
    p_ev.add_argument("--state", type=Path, required=True)
    p_ev.add_argument("--split", required=True, choices=("dev", "test"))
    p_ev.add_argument("--version", type=int, default=None)
    p_ev.add_argument("--seed", type=int, default=0)
    p_ev.add_argument("--allow-test-eval", action="store_true")
    p_ev.add_argument("--predictions", type=Path, default=None)
    p_ev.add_argument("--evaluator", default=None, help="Built-in scorer (exact_match|json_key_f1) or module:func")

    p_wt = sub.add_parser("worst-traces", help="Primitive 4: inspect Nw worst-scoring dev traces")
    p_wt.add_argument("--state", type=Path, required=True)
    p_wt.add_argument("--run-id", default=None)
    p_wt.add_argument("--nw", type=int, default=DEFAULT_NW)
    p_wt.add_argument("--strict-nw-guard", action="store_true")
    p_wt.add_argument("--include-perfect", action="store_true")
    p_wt.add_argument("--split", default=None, choices=("dev", "test"))

    p_ci = sub.add_parser("ci", help="Primitive 5: multi-run paired bootstrap 95% CI")
    p_ci.add_argument("--state", type=Path, required=True)
    p_ci.add_argument("--baseline-run-ids", default=None, help="Comma-separated baseline run IDs")
    p_ci.add_argument("--candidate-run-ids", default=None, help="Comma-separated candidate run IDs")
    p_ci.add_argument("--baseline-version", type=int, default=None)
    p_ci.add_argument("--candidate-version", type=int, default=None)
    p_ci.add_argument("--seeds", default="0,1,2", help="Comma-separated unique seeds (default: 0,1,2)")
    p_ci.add_argument("--split", default="test", choices=("dev", "test"))
    p_ci.add_argument("--evaluator", default=None, help="Built-in scorer or module:func")
    p_ci.add_argument("--alpha", type=float, default=0.05)
    p_ci.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS)
    p_ci.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    p_ci.add_argument("--min-runs", type=int, default=DEFAULT_MIN_RUNS)
    p_ci.add_argument("--bootstrap-mode", default="hierarchical", choices=("hierarchical", "item_paired"))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "init": _cmd_init,
        "inspect": _cmd_inspect,
        "apply": _cmd_apply,
        "rollback": _cmd_rollback,
        "eval": _cmd_eval,
        "worst-traces": _cmd_worst_traces,
        "ci": _cmd_ci,
    }
    try:
        payload = dispatch[args.command](args)
    except (SplitIsolationError, RolloutBudgetExceededError, ValueError, KeyError, IndexError, OSError) as exc:
        err = {"error": type(exc).__name__, "message": str(exc)}
        sys.stderr.write(json.dumps(err, sort_keys=True) + "\n")
        return 2
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
