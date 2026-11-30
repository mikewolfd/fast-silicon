"""Fit and evaluate decision rules from private, human-labelled JSONL and matching scores."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from math import ceil, inf, isfinite, nextafter
import os
from pathlib import Path
from typing import Any

from fast_decision_models._common import softmax_vec
from fast_decision_models.calibration import CalibrationProfile, fit_oos_threshold
from fast_decision_models.label_router import fit_min_similarity
from fast_shared.outcome_eval.decisions import evaluate_clinc_flat, evaluate_multiclass_choice, evaluate_ragtruth_noul

ROWS_ENV = "FAST_SILICON_DECISION_ROWS"
TASKS = ("groundedness", "preference", "routing")


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {number}.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object on line {number}.")
            yield number, row


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _row_is_valid(row: dict[str, Any], labels: dict[str, str]) -> bool:
    task = row.get("task")
    if task == "groundedness":
        return (_nonempty(row.get("context")) and isinstance(row.get("output"), str)
                and type(row.get("is_faithful")) is bool)
    if task == "preference":
        answers = row.get("candidates")
        gold = row.get("gold_idx")
        return (_nonempty(row.get("prompt")) and isinstance(answers, list) and 2 <= len(answers) <= 4
                and all(_nonempty(answer) for answer in answers) and type(gold) is int and 0 <= gold < len(answers))
    label = row.get("label")
    return (task == "routing" and bool(labels) and _nonempty(row.get("text"))
            and isinstance(label, str) and (label == "none" or label in labels))


def _digest(values: Any) -> str:
    return sha256(json.dumps(values, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


def _labels(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    labels = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(labels, dict) or not labels or "none" in labels or not all(
        _nonempty(name) and _nonempty(description) and len(description.splitlines()) == 1
        for name, description in labels.items()
    ):
        raise ValueError("The labels file must map label names to one-line descriptions. Reserve 'none' for out of scope.")
    return labels


def load_split(path: Path, labels: dict[str, str]) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    """Use half the human-labelled source documents for fitting and half for testing."""
    seen: set[str] = set()
    inferred: set[str] = set()
    human = []
    for line, row in _jsonl(path):
        ident = row.get("id")
        origin = row.get("label_source")
        if not _nonempty(ident) or ident in seen:
            raise ValueError(f"Missing or duplicate item ID on line {line}.")
        seen.add(ident)
        if origin == "inferred":
            inferred.add(ident)
            continue
        if origin != "human" or not _nonempty(row.get("source_id")) or not _row_is_valid(row, labels):
            raise ValueError(f"Invalid human decision on line {line}. Check its source ID, task fields and label.")
        human.append(row)
    documents = sorted({row["source_id"] for row in human}, key=lambda key: (_digest(["decision-h1", key]), key))
    if len(documents) < 2:
        raise ValueError("At least two human-labelled source documents are needed for a fit/test split.")
    fit_docs = set(documents[:len(documents) // 2])
    split: dict[str, list[dict[str, Any]]] = {"fit": [], "test": []}
    for row in sorted(human, key=lambda row: row["id"]):
        split["fit" if row["source_id"] in fit_docs else "test"].append(row)
    return split, inferred


def _is_score(value: Any) -> bool:
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def load_scores(path: Path, rows: list[dict[str, Any]], inferred: set[str], labels: dict[str, str]) -> dict[str, Any]:
    data = {}
    for line, score in _jsonl(path):
        ident = score.get("id")
        if not _nonempty(ident) or ident in data:
            raise ValueError(f"Missing or duplicate score ID on line {line}.")
        data[ident] = score
    human_ids = {row["id"] for row in rows}
    if human_ids - data.keys() or data.keys() - human_ids - inferred:
        raise ValueError("Scores must cover exactly the human decisions. Scores on known inferred rows are ignored.")
    result = {}
    for row in rows:
        ident = row["id"]
        task = row["task"]
        if task == "groundedness":
            value = data[ident].get("p_yes")
            valid = _is_score(value) and 0 <= value <= 1
        elif task == "preference":
            value = data[ident].get("scores")
            valid = isinstance(value, list) and len(value) == len(row["candidates"]) and all(map(_is_score, value))
        else:
            value = data[ident].get("scores")
            valid = isinstance(value, dict) and value.keys() == labels.keys() and all(map(_is_score, value.values()))
        if not valid:
            raise ValueError(f"Invalid {task} scores. Check the input fields and candidate or label count.")
        result[ident] = value
    return result


def _margin(distances: list[float], fit_coverage: float) -> float:
    cutoff = sorted(distances, reverse=True)[ceil(fit_coverage * len(distances)) - 1]
    return max(0.0, nextafter(cutoff, -inf))


def _fit_profile(task: str, rows: list[dict[str, Any]], trial: list[Any], names: list[str]) -> CalibrationProfile:
    fit_record = {"n": len(rows), "ids_sha256": _digest([row["id"] for row in rows])}
    if task == "groundedness":
        cut = fit_oos_threshold(trial, [row["is_faithful"] for row in rows], metric="macro_f1")
        margin = _margin([abs(value - cut) for value in trial], 0.75)
        return CalibrationProfile("external-scores", task, "platt", threshold=cut, noise_band=0.0,
                                  confidence_margin=margin, fit_record=fit_record)
    if task == "preference":
        ranked = [sorted(scores, reverse=True) for scores in trial]
        margin = _margin([top - second for top, second, *_ in ranked], 0.68)
        return CalibrationProfile("external-scores", task, "temperature", lead_noise_band=0.0,
                                  confidence_margin=margin, fit_record=fit_record)
    best = [max(names, key=values.__getitem__) for values in trial]
    floor, _ = fit_min_similarity([max(v.values()) for v in trial], best, [row["label"] for row in rows], none_label="none")
    return CalibrationProfile("external-scores", task, "temperature", threshold=floor, noise_band=0.0,
                              lead_noise_band=0.0, fit_record=fit_record)


def _measure(profile: CalibrationProfile, rows: list[dict[str, Any]], scores: list[Any], names: list[str]):
    task = profile.task_key
    metrics: dict[str, Any]
    if task == "groundedness":
        raw = evaluate_ragtruth_noul(rows, scores, threshold=profile.threshold)
        metrics = {key: raw[key] for key in ("auroc", "macro_f1", "brier", "ece_15")}
        decisions = [profile.decide(value) for value in scores]
        gold = ["yes" if row["is_faithful"] else "no" for row in rows]
    elif task == "preference":
        # The existing evaluator's NLL expects uniform widths. Group by candidate count.
        groups = defaultdict(list)
        for row, values in zip(rows, scores, strict=True):
            groups[len(values)].append((row["gold_idx"], softmax_vec(values, 1.0)))
        total_correct = 0.0
        for controls in groups.values():
            truth, probabilities = zip(*controls, strict=True)
            total_correct += sum(evaluate_multiclass_choice(truth, probabilities)["per_item_scores"])
        metrics = {"hard_accuracy": total_correct / len(rows)}
        decisions = [profile.decide_pick(values) for values in scores]
        gold = [row["gold_idx"] for row in rows]
    else:
        decisions = [profile.decide_pick([value[name] for name in names]) for value in scores]
        gold = [row["label"] for row in rows]
        routing = [
            {"intent_name": value, "is_oos": value == "none"} for value in gold
        ]
        names_or_none = [
            names[decision.verdict] if isinstance(decision.verdict, int)
            else "none" if decision.verdict == "out_of_scope" else None
            for decision in decisions
        ]
        raw = evaluate_clinc_flat(routing, names_or_none, oos_label="none")
        metrics = {key: raw[key] for key in ("oos_f1", "oos_auroc")}
        gold = ["out_of_scope" if value == "none" else names.index(value) for value in gold]
    answered = sum(value.verdict != "uncertain" for value in decisions)
    correct = sum(value.verdict == label for value, label in zip(decisions, gold, strict=True))
    return {
        **metrics, "n": len(rows), "answered": answered, "correct": correct, "coverage": answered / len(rows),
        "accuracy_on_answered": correct / answered if answered else None,
        "uncertain_reasons": dict(Counter(value.reason for value in decisions if value.verdict == "uncertain")),
    }


def evaluate(split: dict[str, list[dict[str, Any]]], scores: dict[str, Any], labels: dict[str, str]) -> dict[str, Any]:
    names = sorted(labels)
    tasks = {}
    for task in TASKS:
        fit, test = ([row for row in split[part] if row["task"] == task] for part in ("fit", "test"))
        if not fit or not test:
            if fit or test:
                tasks[task] = {"fit_n": len(fit), "test_n": len(test), "status": "needs data on both splits"}
            continue
        profile = _fit_profile(task, fit, [scores[row["id"]] for row in fit], names)
        if task == "routing":
            profile = replace(profile, fit_record={**profile.fit_record, "labels_sha256": _digest(labels)})
        rule = profile.to_dict()
        frozen_hash = _digest(rule)
        tasks[task] = {"fit_rule": rule, "fit_rule_sha256": frozen_hash,
                       "held_out": _measure(profile, test, [scores[row["id"]] for row in test], names)}
    return tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, help="JSON mapping of routing label names to descriptions")
    parser.add_argument("--scores", type=Path, help="Per-item JSONL model scores. Omit to validate and split only.")
    args = parser.parse_args(argv)
    source = os.environ.get(ROWS_ENV)
    if not source:
        parser.error(f"Set {ROWS_ENV} to the external decision JSONL file.")
    try:
        labels = _labels(args.labels)
        split, inferred = load_split(Path(source).expanduser(), labels)
        report = {
            "inferred_rows_excluded": len(inferred),
            "split": {
                part: {"rows": len(rows), "documents": len({row["source_id"] for row in rows}),
                       "ids_sha256": _digest([row["id"] for row in rows]),
                       "tasks": dict(Counter(row["task"] for row in rows))}
                for part, rows in split.items()
            },
        }
        if args.scores is not None:
            values = load_scores(args.scores, split["fit"] + split["test"], inferred, labels)
            report["evaluation"] = evaluate(split, values, labels)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
