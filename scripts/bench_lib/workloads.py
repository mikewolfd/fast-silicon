"""Case identities, deterministic baselines and offline workload controls.

Each expected ID names one planned observation. Freeze the manifest *before*
dispatch. An ineligible route is recorded separately, never subtracted from
observations. Legacy reports can prove symmetric pairing only.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
import json
from typing import Any

from fast_shared.outcome_eval import evaluate_bfcl_v3, evaluate_multiclass_choice, evaluate_structured_extraction

ID_FIELDS = (
    "scenario",
    "subtask",
    "model",
    "interface",
    "route",
    "chip",
    "option_pair",
    "arm",
    "case",
    "cycle",
    "repeat",
)
ARMS = ("baseline", "candidate")
PAIR_FIELDS = ("scenario", "subtask", "chip", "option_pair", "case", "cycle", "repeat")
REQUIRED_BASELINES = {
    "template-completion": "direct-rendering",
    "comparison-reconciliation": "key-matching",
    "calculation-reasoning": "arithmetic",
}
Row = Mapping[str, Any]


def _identity(row: Row) -> tuple:
    if not isinstance(row, Mapping):
        raise ValueError("expected a mapping")
    bad = [k for k in ID_FIELDS[:-2] if not isinstance(row.get(k), str) or not row[k].strip()]
    bad += [
        k for k in ("cycle", "repeat") if not isinstance(row.get(k), int) or isinstance(row[k], bool) or row[k] < 1
    ]
    if row.get("arm") not in ARMS:
        bad.append("arm")
    if bad:
        raise ValueError(f"invalid {', '.join(bad)} in {_describe(row)}")
    return tuple(row[k] for k in ID_FIELDS)


def _describe(row: Row) -> str:
    return " ".join(f"{k}={row.get(k)!r}" for k in ID_FIELDS)


def _ids(rows: Iterable[Row], kind: str, errors: list[str]) -> Counter:
    counts = Counter()
    for i, row in enumerate(rows):
        try:
            counts[_identity(row)] += 1
        except ValueError as exc:
            errors.append(f"{kind}[{i}] {exc}")
    for key, count in counts.items():
        if count > 1:
            errors.append(f"duplicate {kind} x{count} {_describe(dict(zip(ID_FIELDS, key)))}")
    return counts


def validate_manifest(manifest: Row) -> None:
    """Reject malformed or asymmetric schedules before any model is invoked."""
    if (
        not isinstance(manifest, Mapping)
        or not isinstance(manifest.get("expected"), list)
        or not manifest["expected"]
    ):
        raise ValueError("manifest requires a nonempty expected list")
    errors: list[str] = []
    ids = _ids(manifest["expected"], "expected", errors)
    pairs = defaultdict(Counter)
    for key in ids:
        row = dict(zip(ID_FIELDS, key))
        pairs[tuple(row[k] for k in PAIR_FIELDS)][row["arm"]] += 1
    for pair, counts in pairs.items():
        if counts != Counter(ARMS):
            errors.append(f"unmatched expected pair {dict(zip(PAIR_FIELDS, pair))} arms={dict(counts)}")
    excluded = manifest.get("ineligible", [])
    if not isinstance(excluded, list):
        raise ValueError("ineligible must be a list")
    for i, entry in enumerate(excluded):
        if not isinstance(entry, Mapping) or not all(
            isinstance(entry.get(k), str) and entry[k].strip() for k in ("route", "reason")
        ):
            errors.append(f"ineligible[{i}] requires a route and reason")
        elif any(all(entry[k] == v for k, v in zip(ID_FIELDS, key) if k in entry) for key in ids):
            errors.append(f"ineligible[{i}] overlaps expected route {entry['route']}")
    if errors:
        raise ValueError("\n".join(errors))


def coverage_errors(expected: Sequence[Row], observed: Sequence[Row]) -> list[str]:
    """Compare all IDs in both directions and keep independent child verdicts."""
    errors: list[str] = []
    wanted = _ids(expected, "expected", errors)
    actual = _ids(observed, "observed", errors)
    if not wanted:
        errors.append("no expected observations")
    for reason, keys in (("missing", wanted.keys() - actual.keys()), ("extra", actual.keys() - wanted.keys())):
        for key in sorted(keys):
            errors.append(f"{reason} {_describe(dict(zip(ID_FIELDS, key)))}")
    for row in observed:
        if not isinstance(row, Mapping):
            continue
        if row.get("status") != "ok" or row.get("gate_verdict") != "PASS":
            errors.append(
                f"{_describe(row)} status={row.get('status')} gate={row.get('gate_verdict')} "
                f"{row.get('gate_reasons') or row.get('error') or ''}"
            )
    return errors


def _reconcile(left: Sequence[Row], right: Sequence[Row]) -> dict:
    """Match by exact ID and keep row references when keys repeat."""

    def index(rows):
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row["id"]].append(i)
        return groups

    a, b = index(left), index(right)
    matches = []
    for key in sorted(a.keys() | b.keys()):
        before, after = a[key], b[key]
        if len(before) > 1 or len(after) > 1:
            status = "duplicate"
        elif not before:
            status = "added"
        elif not after:
            status = "removed"
        else:
            status = "equal" if left[before[0]]["cents"] == right[after[0]]["cents"] else "changed"
        matches.append([key, status, before, after])
    return {"rows": matches, "totals": [sum(row["cents"] for row in rows) for rows in (left, right)]}


def deterministic_baseline(case: Row, invoice: Row) -> Any:
    """Use only the source inputs. Control answers never enter these computations."""
    scenario = case["scenario"]
    if scenario == "template-completion":
        return case["template"].format_map(invoice)
    if scenario == "comparison-reconciliation":
        return _reconcile(case["left"], case["right"])
    if scenario == "calculation-reasoning":
        subtotal = sum(qty * unit for qty, unit in invoice["lines"])
        return {"subtotal": subtotal, "balance": subtotal - invoice["credit"], "unit": "USD cents"}
    raise ValueError(f"No deterministic baseline for {scenario}")


def _same(actual: Any, expected: Any) -> bool:
    # JSON numbers and booleans must not compare equal through Python's True == 1.
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _conversation(events: list) -> list:
    """Replay committed user facts. Cancelled turns never enter the history."""
    state, history, pending, answers = {}, {}, {}, []
    for session, event, value in events:
        if event == "set":
            history[session] = state[session] = value
        elif event == "evict":
            state.pop(session, None)
        elif event == "replay":
            state[session] = history[session]
        elif event == "wait":
            pending[session] = value
        elif event == "cancel":
            pending.pop(session, None)
        elif event == "result":
            call_id, answer = value
            if pending.get(session) == call_id:
                history[session] = state[session] = answer
                del pending[session]
        elif event == "get":
            answers.append([session, state.get(session)])
        else:
            raise ValueError(f"Unknown turn {event}")
    return answers


def score_control(case: Row, output: Any, invoice: Row) -> dict[str, Any]:
    """Score a constructed example. Never execute model-generated code or tools."""
    scenario = case["scenario"]
    checks: dict[str, bool] = {}
    if scenario in REQUIRED_BASELINES:
        checks["baseline"] = _same(output, deterministic_baseline(case, invoice))
    elif scenario == "question-answering":
        if case["subtask"] == "field-status":
            expected = [
                "blank" if key in invoice and invoice[key] == "" else "present" if key in invoice else "absent"
                for key in case["fields"]
            ]
            checks["absence"] = output == expected
        else:
            checks["source_span"] = output == invoice["id"]
    elif scenario == "original-writing":
        title = output.get("text", "") if isinstance(output, Mapping) else ""
        checks["length"] = isinstance(title, str) and 3 <= len(title.split()) <= 7 and "\n" not in title
        checks["required"] = isinstance(title, str) and set(case["keywords"]) <= set(title.lower().split())
        checks["complete"] = isinstance(output, Mapping) and output.get("finish_reason") == "stop"
    elif scenario == "verbatim-transcription":
        checks["literal"] = output == invoice["page"]
    elif scenario == "layout-conversion":
        lines = [line.strip() for line in output.splitlines() if line.strip()] if isinstance(output, str) else []
        checks["title"] = lines[:1] == ["# " + invoice["page"].splitlines()[0]]
        checks["body"] = lines[1:2] == [invoice["vendor"]]
        cells = [[v.strip() for v in line.removeprefix("|").removesuffix("|").split("|")] for line in lines[2:]]
        checks["table"] = cells == [["Item", "Qty", "Cents"], ["---"] * 3, *invoice["table"]]
    elif scenario == "structured-extraction" and case["subtask"] == "conflicts":
        expected = {
            key: values[0] if len(values) == 1 else {"conflict": values}
            for key, values in case["values"].items()
            if values
        }
        checks["conflicts"] = _same(output, expected)
    elif scenario == "structured-extraction":
        gold = {
            "id": invoice["id"],
            "date": date.fromisoformat(invoice["date"]).isoformat(),
            "po": invoice["po"],
            "ship_to": None,
            "balance": deterministic_baseline({"scenario": "calculation-reasoning"}, invoice)["balance"],
        }
        metrics = evaluate_structured_extraction(
            [{"schema": case["schema"], "extraction": gold}], [json.dumps(output)]
        )
        checks["schema"] = bool(metrics["per_item_valid"][0])
        checks["values"] = _same(output, gold)
    elif scenario == "editing-revision":
        target = case["source"].replace(case["from"], case["to"], 1)
        checks["revision"] = isinstance(output, Mapping) and output.get("revision") == case["revision"]
        checks["protected"] = isinstance(output, Mapping) and output.get("text") == target
    elif scenario == "summarization-rewriting-translation":
        checks["attribution"] = isinstance(output, str) and output.startswith(case["speaker"] + " said ")
        checks["quotation"] = output == f'{case["speaker"]} said "{case["quote"]}"'
    elif scenario == "classification-search-ranking" and case["subtask"] == "labels":
        gold = [labels.index(answer) for labels, answer in zip(case["labels"], case["answers"], strict=True)]
        checks["choice"] = (
            isinstance(output, list)
            and len(output) == len(gold)
            and all(
                isinstance(row, list) and len(row) == len(labels) for row, labels in zip(output, case["labels"])
            )
            and evaluate_multiclass_choice(gold, output)["top1_accuracy"] == 1
        )
    elif scenario == "classification-search-ranking":
        checks["relevance"] = output == sorted(case["relevance"], key=case["relevance"].get, reverse=True)
    elif scenario == "visual-interpretation":
        # Two images with identical labels. The only difference is the marked box.
        answers = [case["labels"][[bitmap[2][2], bitmap[2][8]].index("1")] for bitmap in case["images"]]
        checks["pair"] = output == answers
    elif scenario == "code-queries-tool-calls":
        if case["subtask"] == "code":
            return {"verdict": "UNVERIFIED", "reason": "no disposable isolated behavior runner"}
        expected = [] if case["subtask"] == "no-call" else [{"lookup": {"id": [invoice["id"]]}}]
        ev = evaluate_bfcl_v3([{"ground_truth": expected, "is_irrelevance": not expected}], [json.dumps(output)])
        calls = [] if not expected else [{"name": "lookup", "arguments": {"id": invoice["id"]}}]
        checks["inert_calls"] = ev["overall_ast_acc"] == 1 and _same(output, {"tool_calls": calls})
    elif scenario == "verification-repair":
        checks["correction"] = output == case["source"].replace(case["wrong"], invoice["id"], 1)
    elif scenario == "multi-turn":
        checks["fresh_and_isolated"] = output == _conversation(case["events"])
    else:
        raise ValueError(f"Unknown workload {scenario!r}")
    return {"verdict": "PASS" if all(checks.values()) else "FAIL", "checks": checks}
