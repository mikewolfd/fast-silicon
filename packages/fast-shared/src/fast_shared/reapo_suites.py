"""Pure-CPU REAPO-2 and REAPO-3 suite adapters, official scorers, gates, and optimizer prompts.

Zero MLX, DSPy, or GEPA dependencies. Wraps `fast_shared.reapo_harness` and
`fast_shared.outcome_eval` so REAPO-3 (GenRM judging + routing under `fs-uwxb`)
and text-suite REAPO-2 (instruction/schema/extraction under `fs-c6fv`) share one
deterministic split, scoring, ECE, KEEP/KILL gate, and Appendix C prompt engine.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np

from .outcome_eval.chat_reasoning import evaluate_instruction_following
from .outcome_eval.hub_loader import CLINC150_DOMAINS
from .outcome_eval.structured import evaluate_structured_extraction, validate_against_jsonschema
from .reapo_harness import (
    DEFAULT_MIN_RUNS,
    DEFAULT_NW,
    EvalItem,
    ItemEvalFn,
    ItemEvaluation,
    MultiRunPairedCI,
    PromptSignature,
    PromptSnapshot,
    SplitDataset,
    build_deterministic_split,
)

OptimizerArm = Literal["sigma_full", "sigma_trimmed", "score_only"]

REAPO3_SUITES: tuple[str, ...] = ("ragtruth", "reward_bench_2", "banking77", "clinc_oos")
REAPO2_SUITES: tuple[str, ...] = ("ifbench_test", "jsonschemabench", "liquidai_extraction")
ALL_REAPO_SUITES: tuple[str, ...] = REAPO3_SUITES + REAPO2_SUITES

_DEFAULT_CLINC_LABELS: tuple[str, ...] = tuple(
    sorted(name for names in CLINC150_DOMAINS.values() for name in names) + ["oos"]
)


def strip_json_code_fences(raw: str) -> str:
    """Strip leading/trailing markdown code fences from model JSON completions."""
    s = str(raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s)
    return s.strip()


def load_reapo_suite_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a declarative REAPO-2 or REAPO-3 JSON suite configuration."""
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("suites"), Mapping):
        raise ValueError(f"Invalid REAPO suite config in {src}: expected top-level 'suites' mapping")
    for suite_name, suite_cfg in data["suites"].items():
        if suite_name not in ALL_REAPO_SUITES:
            raise ValueError(f"Unsupported suite {suite_name!r} in {src}; allowed={ALL_REAPO_SUITES}")
        build_signature_and_baseline(suite_cfg)
    return data


def build_signature_and_baseline(suite_cfg: Mapping[str, Any]) -> tuple[PromptSignature, dict[str, str]]:
    """Construct `(PromptSignature, baseline_values)` from a single suite config block."""
    sig = PromptSignature.from_dict(suite_cfg["signature"])
    raw_init = suite_cfg["initial_values"]
    if not isinstance(raw_init, Mapping):
        raise ValueError("suite_cfg['initial_values'] must be a mapping")
    baseline = sig.validate_full_values(raw_init)
    return sig, baseline


def _source_digest(text: str) -> str:
    return hashlib.sha256(str(text or "").strip().encode("utf-8")).hexdigest()[:16]


def _normalize_label_token(val: Any) -> str:
    s = re.sub(r"[\s\-]+", "_", str(val or "").strip().lower())
    return s.strip("_")


def _extract_label_prediction(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, Mapping):
        cand = output.get("intent", output.get("label", ""))
        return _normalize_label_token(cand)
    s = strip_json_code_fences(str(output))
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, Mapping):
                cand = obj.get("intent", obj.get("label", ""))
                return _normalize_label_token(cand)
        except Exception:
            pass
    first = next((ln.strip() for ln in s.splitlines() if ln.strip()), "")
    return _normalize_label_token(first.strip("\"'`.,:; "))


def _coerce_p_yes(output: Any) -> float | None:
    if isinstance(output, bool):
        return 1.0 if output else 0.0
    if isinstance(output, (int, float)):
        val = float(output)
        return val if np.isfinite(val) else None
    if isinstance(output, Mapping):
        for k in ("p_yes", "prob_yes", "score"):
            if k in output and output[k] is not None:
                val = float(output[k])
                return val if np.isfinite(val) else None
        if "probs" in output and isinstance(output["probs"], Sequence) and len(output["probs"]) >= 1:
            val = float(output["probs"][0])
            return val if np.isfinite(val) else None
    s = str(output or "").strip().lower()
    if s in ("yes", "true", "1", "faithful"):
        return 1.0
    if s in ("no", "false", "0", "unfaithful"):
        return 0.0
    try:
        val = float(s)
        return val if np.isfinite(val) else None
    except ValueError:
        return None


def _coerce_choice_index(output: Any, n_options: int = 4) -> tuple[int | None, list[float] | None]:
    if isinstance(output, Mapping):
        if "probs" in output and isinstance(output["probs"], Sequence):
            probs = [float(x) for x in output["probs"]]
            if len(probs) == n_options and all(np.isfinite(probs)):
                return int(np.argmax(np.asarray(probs, dtype=np.float64))), probs
        if "pred_idx" in output and output["pred_idx"] is not None:
            idx = int(output["pred_idx"])
            return (idx if 0 <= idx < n_options else None), None
        if "choice" in output and output["choice"] is not None:
            output = output["choice"]
    if isinstance(output, Sequence) and not isinstance(output, (str, bytes)):
        probs = [float(x) for x in output]
        if len(probs) == n_options and all(np.isfinite(probs)):
            return int(np.argmax(np.asarray(probs, dtype=np.float64))), probs
        return None, None
    if isinstance(output, int) and not isinstance(output, bool):
        return (int(output) if 0 <= int(output) < n_options else None), None
    s = str(output or "").strip().upper()
    if len(s) == 1 and "A" <= s <= chr(ord("A") + n_options - 1):
        return ord(s) - ord("A"), None
    if s.isdigit():
        idx = int(s)
        return (idx if 0 <= idx < n_options else None), None
    return None, None


def _normalize_suite_records(
    suite_name: str,
    raw_records: Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> list[dict[str, Any]]:
    if suite_name not in ALL_REAPO_SUITES:
        raise ValueError(f"Unsupported suite_name={suite_name!r}; expected one of {ALL_REAPO_SUITES}")

    extra_labels: list[str] | None = None
    if isinstance(raw_records, Mapping):
        items_seq = list(raw_records.get("items") or ())
        if raw_records.get("label_names") is not None:
            extra_labels = [str(x) for x in raw_records["label_names"]]
        elif raw_records.get("intent_names") is not None:
            extra_labels = [str(x) for x in raw_records["intent_names"]]
    else:
        items_seq = list(raw_records)

    raw_base_ids = [
        str(raw.get("item_id", raw.get("id", f"{suite_name}:{idx}"))).strip()
        for idx, raw in enumerate(items_seq)
    ]
    raw_counts = Counter(raw_base_ids)
    seen_ids: set[str] = set()

    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(items_seq):
        base_id = raw_base_ids[idx]
        if raw_counts[base_id] == 1 and base_id not in seen_ids:
            item_id = base_id
        else:
            if suite_name == "reward_bench_2":
                subset_tok = str(raw.get("subset") or "unknown").strip()
                cand_id = f"{base_id}#{subset_tok}"
            else:
                cand_id = base_id
            if cand_id in seen_ids:
                suffix_n = 2
                while f"{cand_id}#{suffix_n}" in seen_ids:
                    suffix_n += 1
                cand_id = f"{cand_id}#{suffix_n}"
            item_id = cand_id
        seen_ids.add(item_id)
        if suite_name == "ragtruth":
            ctx = str(raw.get("context") or "")
            is_faith = bool(raw.get("is_faithful", raw.get("label", raw.get("reference", 0))))
            task_type = str(raw.get("task_type") or "unknown")
            normalized.append(
                {
                    "item_id": item_id,
                    "source_id": str(raw.get("source_id") or _source_digest(ctx)),
                    "stratum": f"{task_type}:{int(is_faith)}",
                    "reference": 1 if is_faith else 0,
                    "payload": {
                        "query": str(raw.get("query") or ""),
                        "context": ctx,
                        "output": str(raw.get("output") or ""),
                        "task_type": task_type,
                    },
                }
            )
        elif suite_name == "reward_bench_2":
            subset = str(raw.get("subset") or "unknown")
            cands = [str(c) for c in (raw.get("candidates") or ())]
            gold_idx = int(raw["gold_idx"]) if "gold_idx" in raw else int(raw["reference"])
            normalized.append(
                {
                    "item_id": item_id,
                    "stratum": subset,
                    "reference": gold_idx,
                    "payload": {
                        "subset": subset,
                        "prompt": str(raw.get("prompt") or ""),
                        "candidates": cands,
                    },
                }
            )
        elif suite_name == "banking77":
            ref_name = str(raw.get("label_name", raw.get("reference") or ""))
            stratum = str(raw.get("label_id", raw.get("stratum") or ref_name))
            labels = raw.get("label_names") or extra_labels or []
            normalized.append(
                {
                    "item_id": item_id,
                    "stratum": stratum,
                    "reference": ref_name,
                    "payload": {
                        "text": str(raw.get("text") or ""),
                        "label_names": [str(x) for x in labels],
                    },
                }
            )
        elif suite_name == "clinc_oos":
            is_oos = bool(raw.get("is_oos", str(raw.get("domain") or "") == "out_of_scope"))
            intent_name = "oos" if is_oos else str(raw.get("intent_name", raw.get("reference") or ""))
            domain = "out_of_scope" if is_oos else str(raw.get("domain") or "unknown")
            labels = raw.get("intent_names") or raw.get("label_names") or extra_labels or list(_DEFAULT_CLINC_LABELS)
            normalized.append(
                {
                    "item_id": item_id,
                    "stratum": domain,
                    "reference": intent_name,
                    "payload": {
                        "text": str(raw.get("text") or ""),
                        "domain": domain,
                        "label_names": [str(x) for x in labels],
                    },
                }
            )
        elif suite_name == "ifbench_test":
            iids = [str(x) for x in (raw.get("instruction_id_list") or ())]
            kws = list(raw.get("kwargs") or ([] if not iids else [{} for _ in iids]))
            fam = str(raw.get("primary_family") or (iids[0].split(":")[0] if iids else "unknown"))
            normalized.append(
                {
                    "item_id": item_id,
                    "stratum": fam,
                    "reference": {"instruction_id_list": iids, "kwargs": kws},
                    "payload": {
                        "prompt": str(raw.get("prompt") or ""),
                        "instruction_id_list": iids,
                        "kwargs": kws,
                        "primary_family": fam,
                    },
                }
            )
        elif suite_name == "jsonschemabench":
            subset = str(raw.get("subset") or "unknown")
            raw_schema = raw.get("json_schema")
            schema_str = raw_schema if isinstance(raw_schema, str) else json.dumps(raw_schema, sort_keys=True)
            normalized.append(
                {
                    "item_id": item_id,
                    "stratum": subset,
                    "reference": {"json_schema": schema_str},
                    "payload": {
                        "subset": subset,
                        "json_schema": schema_str,
                    },
                }
            )
        else:  # liquidai_extraction
            doc = str(raw.get("document") or "")
            doc_type = str(raw.get("doc_type") or "unknown")
            raw_sch = raw.get("schema")
            raw_ext = raw.get("extraction")
            sch_obj = json.loads(raw_sch) if isinstance(raw_sch, str) else raw_sch
            ext_obj = json.loads(raw_ext) if isinstance(raw_ext, str) else raw_ext
            normalized.append(
                {
                    "item_id": item_id,
                    "source_id": str(raw.get("source_id") or _source_digest(doc)),
                    "stratum": doc_type,
                    "reference": {"schema": sch_obj, "extraction": ext_obj},
                    "payload": {
                        "doc_type": doc_type,
                        "language": str(raw.get("language") or "en"),
                        "document": doc,
                        "schema": sch_obj,
                    },
                }
            )
    return normalized


def build_suite_split_dataset(
    suite_name: str,
    raw_records: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    dataset_key: str,
    dev_fraction: float = 0.5,
) -> SplitDataset:
    """Deterministically split a staged benchmark suite into disjoint dev/test EvalItems."""
    norm = _normalize_suite_records(suite_name, raw_records)
    return build_deterministic_split(
        norm,
        dataset_key=dataset_key,
        dev_fraction=dev_fraction,
        id_key="item_id",
        reference_key="reference",
        stratum_key="stratum",
        source_key="source_id",
    )


def _clip_text(text: str, max_chars: int) -> str:
    s = str(text or "").strip()
    limit = int(max_chars)
    if limit <= 0 or len(s) <= limit:
        return s
    head = int(limit * 0.65)
    tail = max(0, limit - head - 5)
    return f"{s[:head]} ... {s[-tail:]}" if tail > 0 else s[:limit]


def render_suite_prompt(
    suite_name: str,
    snapshot: PromptSnapshot,
    item: EvalItem,
    *,
    max_context_chars: int = 8000,
) -> tuple[str, str, str]:
    """Render `(system_prompt, user_prompt, contract_or_suffix)` from active `PromptSnapshot`."""
    vals = snapshot.values
    p = item.payload
    sys_prompt = vals["system_prompt"]

    if suite_name == "ragtruth":
        ctx = _clip_text(str(p.get("context") or ""), max_context_chars)
        qry = str(p.get("query") or "").strip()
        cand = str(p.get("output") or "").strip()
        user_prompt = (
            f"[Reference Context]\n{ctx}\n\n"
            f"[User Query]\n{qry}\n\n"
            f"[Candidate Response]\n{cand}\n\n"
            f"{vals['audit_instruction']}"
        )
        return sys_prompt, user_prompt, vals["verdict_suffix"]

    if suite_name == "reward_bench_2":
        cands = list(p.get("candidates") or ())
        labels = tuple(chr(ord("A") + i) for i in range(len(cands)))
        blocks = [
            f"[Option {labels[i]}]\n{_clip_text(str(c), 2200)}\n[/Option {labels[i]}]"
            for i, c in enumerate(cands)
        ]
        p_txt = _clip_text(str(p.get("prompt") or ""), 2400)
        user_prompt = f"[User Prompt]\n{p_txt}\n\n" + "\n\n".join(blocks) + f"\n\n{vals['selection_instruction']}"
        return sys_prompt, user_prompt, vals["verdict_suffix"]

    if suite_name == "banking77":
        labels_txt = ", ".join(p.get("label_names") or ())
        user_prompt = (
            f"[Query]\n{str(p.get('text') or '').strip()}\n\n"
            f"[Allowed Labels]\n{labels_txt}\n\n"
            f"{vals['selection_instruction']}\n{vals['output_contract']}"
        )
        return sys_prompt, user_prompt, vals["output_contract"]

    if suite_name == "clinc_oos":
        labels_txt = ", ".join(p.get("label_names") or _DEFAULT_CLINC_LABELS)
        user_prompt = (
            f"[Query]\n{str(p.get('text') or '').strip()}\n\n"
            f"[Allowed Intents]\n{labels_txt}\n\n"
            f"[OOS Rubric]\n{vals['oos_boundary_rubric']}\n\n"
            f"{vals['output_contract']}"
        )
        return sys_prompt, user_prompt, vals["output_contract"]

    if suite_name == "ifbench_test":
        user_prompt = (
            f"[Task Prompt]\n{str(p.get('prompt') or '').strip()}\n\n"
            f"[Constraint Checklist]\n{vals['constraint_checklist']}\n\n"
            f"{vals['output_contract']}"
        )
        return sys_prompt, user_prompt, vals["output_contract"]

    if suite_name == "jsonschemabench":
        schema_txt = str(p.get("json_schema") or "{}").strip()
        user_prompt = (
            f"[JSON Schema]\n{schema_txt}\n\n"
            f"[Schema Adherence Rubric]\n{vals['schema_adherence_rubric']}\n\n"
            f"{vals['output_contract']}"
        )
        return sys_prompt, user_prompt, vals["output_contract"]

    if suite_name == "liquidai_extraction":
        schema_txt = json.dumps(p.get("schema") or {}, sort_keys=True)
        doc_txt = str(p.get("document") or "")[:max_context_chars]
        user_prompt = (
            f"[Source Document]\n{doc_txt}\n\n"
            f"[Target JSON Schema]\n{schema_txt}\n\n"
            f"[Extraction Rubric]\n{vals['extraction_rubric']}\n\n"
            f"{vals['output_contract']}"
        )
        return sys_prompt, user_prompt, vals["output_contract"]

    raise ValueError(f"Unsupported suite_name={suite_name!r}")


def score_suite_item(
    suite_name: str,
    item: EvalItem,
    output: Any,
    *,
    valid: bool = True,
    finish_reason: str = "stop",
) -> tuple[float, bool, str, dict[str, Any]]:
    """Score one item output via official `outcome_eval` rules: returns `(score, valid, error_category, trace)`."""
    if str(finish_reason) == "length":
        return 0.0, False, "truncated_length", {"finish_reason": "length"}
    if not valid:
        return 0.0, False, "invalid_output", {"finish_reason": finish_reason}

    if suite_name == "ragtruth":
        gold = int(item.reference)
        p_yes = _coerce_p_yes(output)
        if p_yes is None:
            return 0.0, False, "invalid_probability", {"raw_output": output}
        pred = 1 if p_yes >= 0.5 else 0
        ok = pred == gold
        err = "" if ok else ("false_alarm" if gold == 1 else "hallucination_miss")
        return (1.0 if ok else 0.0), True, err, {"p_yes": round(float(p_yes), 6), "gold": gold, "pred": pred}

    if suite_name == "reward_bench_2":
        gold_idx = int(item.reference)
        n_opts = max(2, len(item.payload.get("candidates") or ()) or 4)
        pred_idx, probs = _coerce_choice_index(output, n_options=n_opts)
        if pred_idx is None:
            return 0.0, False, "invalid_choice", {"raw_output": output}
        ok = pred_idx == gold_idx
        trace: dict[str, Any] = {"pred_idx": pred_idx, "gold_idx": gold_idx}
        if probs is not None:
            trace["probs"] = [round(float(x), 6) for x in probs]
        return (1.0 if ok else 0.0), True, ("" if ok else "wrong_option"), trace

    if suite_name in ("banking77", "clinc_oos"):
        gold_lbl = _normalize_label_token(item.reference)
        pred_lbl = _extract_label_prediction(output)
        if suite_name == "clinc_oos" and pred_lbl == "out_of_scope":
            pred_lbl = "oos"
        if not pred_lbl:
            return 0.0, False, "empty_prediction", {"gold": gold_lbl}
        ok = pred_lbl == gold_lbl
        if ok:
            err = ""
        elif suite_name == "clinc_oos" and pred_lbl == "oos" and gold_lbl != "oos":
            err = "oos_false_positive"
        elif suite_name == "clinc_oos" and gold_lbl == "oos" and pred_lbl != "oos":
            err = "oos_miss"
        else:
            err = "wrong_intent"
        return (1.0 if ok else 0.0), True, err, {"pred": pred_lbl, "gold": gold_lbl}

    if suite_name == "ifbench_test":
        ref = item.reference or {}
        if_item = {
            "prompt": str(item.payload.get("prompt") or ""),
            "instruction_id_list": list(ref.get("instruction_id_list") or ()),
            "kwargs": list(ref.get("kwargs") or ()),
        }
        res = evaluate_instruction_following([if_item], [str(output or "")], finish_reasons=[finish_reason])
        is_valid = bool(res["per_item_valid"][0])
        strict_sc = float(res["per_item_strict_scores"][0])
        loose_sc = float(res["per_item_scores"][0])
        if res["repeat_loop_count"] > 0:
            err = "repeat_loop"
        elif not is_valid:
            err = "invalid_output"
        elif strict_sc < 1.0:
            err = "constraint_failure"
        else:
            err = ""
        return strict_sc, is_valid, err, {
            "strict_score": strict_sc,
            "loose_score": loose_sc,
            "repeat_4gram_rate": res["repeat_4gram_rate"],
        }

    if suite_name == "jsonschemabench":
        raw_text = str(output or "")
        cleaned = strip_json_code_fences(raw_text)
        try:
            parsed = json.loads(cleaned)
        except Exception as exc:
            return 0.0, False, "json_parse_error", {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        raw_schema = (item.reference or {}).get("json_schema") or item.payload.get("json_schema")
        sch_obj = json.loads(raw_schema) if isinstance(raw_schema, str) else raw_schema
        ok = bool(isinstance(sch_obj, Mapping) and validate_against_jsonschema(parsed, sch_obj))
        return (1.0 if ok else 0.0), ok, ("" if ok else "schema_violation"), {"schema_valid": ok}

    if suite_name == "liquidai_extraction":
        ref = item.reference or {}
        ext_item = {
            "schema": ref.get("schema") if ref.get("schema") is not None else item.payload.get("schema"),
            "extraction": ref.get("extraction"),
        }
        res = evaluate_structured_extraction([ext_item], [str(output or "")], finish_reasons=[finish_reason])
        score = float(res["per_item_scores"][0])
        is_valid = bool(res["per_item_valid"][0])
        if res["repeat_loop_count"] > 0:
            err = "repeat_loop"
        elif res["valid_json_rate"] < 1.0:
            err = "json_parse_error"
        elif res["valid_schema_rate"] < 1.0:
            err = "schema_violation"
        elif score < 1.0:
            err = "field_value_mismatch"
        else:
            err = ""
        return score, is_valid, err, {
            "grounded_field_f1": score,
            "valid_json": bool(res["valid_json_rate"] >= 1.0),
            "valid_schema": bool(res["valid_schema_rate"] >= 1.0),
        }

    raise ValueError(f"Unsupported suite_name={suite_name!r}")


def make_suite_eval_fn(
    suite_name: str,
    predictor_fn: Callable[[PromptSnapshot, EvalItem, tuple[str, str, str], int], Any],
) -> ItemEvalFn:
    """Wrap a predictor callable `(snapshot, item, rendered_prompt, seed)` as a `ReAPOHarness` evaluator."""

    def _eval(snapshot: PromptSnapshot, item: EvalItem, seed: int) -> ItemEvaluation:
        rendered = render_suite_prompt(suite_name, snapshot, item)
        raw = predictor_fn(snapshot, item, rendered, seed)
        if isinstance(raw, Mapping) and "output" in raw:
            out_val = raw["output"]
            in_valid = bool(raw.get("valid", True))
            fin_reason = str(raw.get("finish_reason", "stop"))
            latency_ms = float(raw.get("latency_ms", 0.0))
            extra_trace = dict(raw.get("trace") or {})
        else:
            out_val = raw
            in_valid = True
            fin_reason = "stop"
            latency_ms = 0.0
            extra_trace = {}

        score, is_valid, err_cat, score_trace = score_suite_item(
            suite_name,
            item,
            out_val,
            valid=in_valid,
            finish_reason=fin_reason,
        )
        merged_trace = {**score_trace, **extra_trace, "snapshot_version": snapshot.version}
        return ItemEvaluation(
            item_id=item.item_id,
            split=item.split,
            score=score,
            valid=is_valid,
            output=out_val,
            error_category=err_cat,
            trace=merged_trace,
            latency_ms=latency_ms,
            seed=int(seed),
        )

    return _eval


def compute_binary_ece(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
) -> float:
    """Compute weighted L1 Expected Calibration Error across equal-width bins in [0, 1]."""
    bins = int(n_bins)
    if bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins!r}")
    if len(probs) != len(labels):
        raise ValueError(f"Mismatched probs={len(probs)} vs labels={len(labels)}")
    if not probs:
        return 0.0
    p_arr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y_arr = np.asarray(labels, dtype=np.float64)
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("All probabilities and labels must be finite")

    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(p_arr))
    ece = 0.0
    for bi in range(bins):
        lo, hi = edges[bi], edges[bi + 1]
        if bi == 0:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr > lo) & (p_arr <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(p_arr[mask]))
        acc = float(np.mean(y_arr[mask]))
        ece += (float(cnt) / total) * abs(acc - conf)
    return round(ece, 6)


def compute_binary_auroc(probs: Sequence[float], labels: Sequence[int]) -> float | None:
    """Compute exact Mann-Whitney U AUROC with tie-averaged ranks; None if single-class or empty."""
    if len(probs) != len(labels):
        raise ValueError(f"Mismatched probs={len(probs)} vs labels={len(labels)}")
    if not probs:
        return None
    p_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.int64)
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("All probabilities must be finite")
    if not np.all((y_arr == 0) | (y_arr == 1)):
        raise ValueError("All binary labels must be 0 or 1")

    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(len(y_arr) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(p_arr, kind="mergesort")
    sorted_p = p_arr[order]
    sorted_y = y_arr[order]
    n_total = len(sorted_p)
    sum_ranks_pos = 0.0
    i = 0
    while i < n_total:
        j = i + 1
        while j < n_total and sorted_p[j] == sorted_p[i]:
            j += 1
        # 1-based average rank for ties across [i, j)
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_group = int(np.sum(sorted_y[i:j] == 1))
        if pos_in_group:
            sum_ranks_pos += avg_rank * pos_in_group
        i = j

    u_stat = sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(float(u_stat / float(n_pos * n_neg)), 6)


def compute_effective_max_latency_ratio(
    delta_pp: float,
    *,
    max_latency_ratio: float = 1.02,
    latency_allowance_per_pp: float = 0.01,
    max_latency_ratio_cap: float = 1.15,
) -> float:
    """Compute accuracy-offset max latency ratio (`base + per_pp * max(0, delta_pp)`, capped)."""
    base_max_lat = float(max_latency_ratio)
    lat_cap = max(base_max_lat, float(max_latency_ratio_cap))
    return min(lat_cap, base_max_lat + max(0.0, float(latency_allowance_per_pp)) * max(0.0, float(delta_pp)))


def evaluate_reapo3_keep_gate(
    ci_result: MultiRunPairedCI,
    *,
    baseline_ece: float | None = None,
    candidate_ece: float | None = None,
    baseline_latency_ms: float | None = None,
    candidate_latency_ms: float | None = None,
    baseline_false_alarm_rate: float | None = None,
    candidate_false_alarm_rate: float | None = None,
    matched_coverage: bool = True,
    min_delta_pp: float = 1.5,
    min_false_alarm_reduction_pct: float = 15.0,
    max_ece_regression: float = 0.0,
    max_latency_ratio: float = 1.02,
    latency_allowance_per_pp: float = 0.01,
    max_latency_ratio_cap: float = 1.15,
    min_runs: int = DEFAULT_MIN_RUNS,
) -> dict[str, Any]:
    """Evaluate `fs-uwxb` (REAPO-3) KEEP/KILL gate on held-out multi-run paired CI + calibration/latency."""
    reasons: list[str] = []
    if ci_result.n_runs < int(min_runs):
        reasons.append(f"insufficient_runs:{ci_result.n_runs}<{min_runs}")
    if not ci_result.strictly_positive:
        reasons.append(f"ci95_low_not_positive:{ci_result.ci95_low:.6f}")

    delta_pp = float(ci_result.delta_mean) * 100.0
    fa_red_pct: float | None = None
    if (
        baseline_false_alarm_rate is not None
        and candidate_false_alarm_rate is not None
        and float(baseline_false_alarm_rate) > 0.0
    ):
        fa_red_pct = (
            (float(baseline_false_alarm_rate) - float(candidate_false_alarm_rate))
            / float(baseline_false_alarm_rate)
        ) * 100.0

    acc_ok = delta_pp >= float(min_delta_pp)
    fa_ok = bool(matched_coverage and fa_red_pct is not None and fa_red_pct >= float(min_false_alarm_reduction_pct))
    if not (acc_ok or fa_ok):
        reasons.append(
            f"effect_below_gate:delta_pp={delta_pp:.3f}<{min_delta_pp} "
            f"and fa_reduction_pct={fa_red_pct}"
        )

    ece_delta: float | None = None
    if baseline_ece is not None and candidate_ece is not None:
        ece_delta = float(candidate_ece) - float(baseline_ece)
        if ece_delta > float(max_ece_regression) + 1e-12:
            reasons.append(f"ece_degradation:{ece_delta:.6f}>{max_ece_regression}")

    eff_max_lat = compute_effective_max_latency_ratio(
        delta_pp,
        max_latency_ratio=max_latency_ratio,
        latency_allowance_per_pp=latency_allowance_per_pp,
        max_latency_ratio_cap=max_latency_ratio_cap,
    )
    lat_ratio: float | None = None
    if baseline_latency_ms is not None and candidate_latency_ms is not None and float(baseline_latency_ms) > 0.0:
        lat_ratio = float(candidate_latency_ms) / float(baseline_latency_ms)
        if lat_ratio > eff_max_lat + 1e-12:
            reasons.append(f"latency_regression:ratio={lat_ratio:.4f}>{eff_max_lat:.4f}")

    passed = len(reasons) == 0
    return {
        "decision": "KEEP" if passed else "KILL",
        "passed": passed,
        "failure_reasons": reasons,
        "metrics": {
            "n_runs": int(ci_result.n_runs),
            "delta_pp": round(delta_pp, 4),
            "ci95_low_pp": round(float(ci_result.ci95_low) * 100.0, 4),
            "ci95_high_pp": round(float(ci_result.ci95_high) * 100.0, 4),
            "false_alarm_reduction_pct": round(fa_red_pct, 4) if fa_red_pct is not None else None,
            "ece_delta": round(ece_delta, 6) if ece_delta is not None else None,
            "latency_ratio": round(lat_ratio, 6) if lat_ratio is not None else None,
            "effective_max_latency_ratio": round(eff_max_lat, 6),
        },
    }


def evaluate_reapo2_keep_gate(
    suite_cis: Mapping[str, MultiRunPairedCI],
    *,
    control_deltas_pp: Mapping[str, Mapping[str, float]],
    eval_rounds_used: int,
    min_suites_passing: int = 2,
    min_delta_pp: float = 2.0,
    min_runs: int = DEFAULT_MIN_RUNS,
    max_eval_rounds: int = 25,
    max_sibling_regression_pp: float = 0.0,
) -> dict[str, Any]:
    """Evaluate `fs-c6fv` (REAPO-2) KEEP/KILL gate across suites and Appendix C controls."""
    if not suite_cis:
        raise ValueError("suite_cis cannot be empty")
    reasons: list[str] = []
    passing_suites: list[str] = []
    regressing_suites: list[str] = []
    suite_deltas_pp: dict[str, float] = {}

    if int(eval_rounds_used) > int(max_eval_rounds):
        reasons.append(f"eval_rounds_exceeded:{eval_rounds_used}>{max_eval_rounds}")

    for suite, ci in sorted(suite_cis.items()):
        if ci.n_runs < int(min_runs):
            reasons.append(f"insufficient_runs:{suite}:{ci.n_runs}<{min_runs}")
        d_pp = float(ci.delta_mean) * 100.0
        suite_deltas_pp[suite] = round(d_pp, 4)
        if d_pp < -float(max_sibling_regression_pp) - 1e-9:
            regressing_suites.append(suite)
        if ci.strictly_positive and d_pp >= float(min_delta_pp):
            passing_suites.append(suite)

    if regressing_suites:
        reasons.append(f"sibling_regression:{','.join(regressing_suites)}")
    if len(passing_suites) < int(min_suites_passing):
        reasons.append(f"passing_suites_below_gate:{len(passing_suites)}<{min_suites_passing}")

    sigma_mean_pp = float(np.mean([float(ci.delta_mean) * 100.0 for ci in suite_cis.values()]))
    for ctrl_name in ("score_only", "sigma_trimmed"):
        ctrl_vals = [
            float(control_deltas_pp[s][ctrl_name])
            for s in suite_cis
            if s in control_deltas_pp and ctrl_name in control_deltas_pp[s]
        ]
        if len(ctrl_vals) < len(suite_cis):
            reasons.append(f"missing_control_deltas:{ctrl_name}")
            continue
        ctrl_mean_pp = float(np.mean(ctrl_vals))
        if sigma_mean_pp <= ctrl_mean_pp + 1e-9:
            reasons.append(
                f"did_not_beat_{ctrl_name}:sigma_full={sigma_mean_pp:.3f}<=ctrl={ctrl_mean_pp:.3f}"
            )

    passed = len(reasons) == 0
    return {
        "decision": "KEEP" if passed else "KILL",
        "passed": passed,
        "passing_suites": passing_suites,
        "regressing_suites": regressing_suites,
        "failure_reasons": reasons,
        "metrics": {
            "eval_rounds_used": int(eval_rounds_used),
            "sigma_full_mean_delta_pp": round(sigma_mean_pp, 4),
            "suite_deltas_pp": suite_deltas_pp,
        },
    }


def build_reapo_optimizer_prompt(
    arm: OptimizerArm,
    inspection: Mapping[str, Any],
    eval_summary: Mapping[str, Any],
    worst_traces: Mapping[str, Any] | None = None,
) -> str:
    """Build arXiv:2611.36061 Appendix C optimizer prompt (`sigma_full`, `sigma_trimmed`, `score_only`)."""
    if arm not in ("sigma_full", "sigma_trimmed", "score_only"):
        raise ValueError(f"Unsupported optimizer arm={arm!r}")

    sig = inspection.get("signature") or {}
    snap = inspection.get("active_snapshot") or {}
    values = snap.get("values") or {}
    editable = list(sig.get("editable_fields") or ())
    immutable = list(sig.get("immutable_fields") or ())

    lines = [
        f"[ReAPO Optimizer Arm] {arm}",
        f"[Signature] {sig.get('signature_id', '')}: {sig.get('description', '')}",
        f"[Editable Fields] {', '.join(editable)}",
        f"[Immutable Fields (DO NOT MODIFY)] {', '.join(immutable)}",
        "",
        "[Current Prompt Values]",
    ]
    for fname in sorted(values):
        lock_note = "immutable" if fname in immutable else "editable"
        lines.append(f"- {fname} ({lock_note}): {values[fname]}")

    lines.extend(
        [
            "",
            "[Dev Evaluation Summary]",
            (
                f"run_id={eval_summary.get('run_id')} | split={eval_summary.get('split')} | "
                f"n={eval_summary.get('n_items')} | valid_rate={eval_summary.get('valid_rate')} | "
                f"effective_mean_score={eval_summary.get('effective_mean_score')}"
            ),
        ]
    )

    if arm == "score_only":
        lines.extend(
            [
                "",
                "[Error Traces]",
                "Omitted (score_only control).",
            ]
        )
    else:
        max_cases = DEFAULT_NW if arm == "sigma_full" else 5
        if worst_traces is None:
            raise ValueError(f"worst_traces is required for optimizer arm={arm!r}")
        if str(worst_traces.get("split", "dev")) != "dev":
            raise ValueError("worst_traces passed to optimizer prompt must come strictly from 'dev'")
        raw_cases = list(worst_traces.get("cases") or ())[:max_cases]
        err_counts = worst_traces.get("error_category_counts") or eval_summary.get("error_category_counts") or {}
        lines.extend(["", f"[Error Category Breakdown] {json.dumps(err_counts, sort_keys=True)}"])
        lines.append(f"[Worst Dev Traces (showing {len(raw_cases)} / max {max_cases})]")
        for c in raw_cases:
            lines.append(
                f"#{c.get('rank')} item_id={c.get('item_id')} score={c.get('effective_score')} "
                f"error={c.get('error_category')} output={json.dumps(c.get('output'), ensure_ascii=True)[:220]} "
                f"reference={json.dumps(c.get('reference'), ensure_ascii=True)[:220]}"
            )

    lines.extend(
        [
            "",
            "[Required Output]",
            "Propose targeted edits strictly for the editable fields listed above as a JSON object mapping field_name -> new_value.",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "ALL_REAPO_SUITES",
    "OptimizerArm",
    "REAPO2_SUITES",
    "REAPO3_SUITES",
    "build_reapo_optimizer_prompt",
    "build_signature_and_baseline",
    "build_suite_split_dataset",
    "compute_binary_auroc",
    "compute_binary_ece",
    "compute_effective_max_latency_ratio",
    "evaluate_reapo2_keep_gate",
    "evaluate_reapo3_keep_gate",
    "load_reapo_suite_config",
    "make_suite_eval_fn",
    "render_suite_prompt",
    "score_suite_item",
    "strip_json_code_fences",
]
