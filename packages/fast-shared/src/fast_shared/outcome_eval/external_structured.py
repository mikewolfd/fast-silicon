"""Generic, domain-neutral external structured-extraction JSONL benchmark loader & scorer.

Allows running any local, user-supplied structured JSON extraction evaluation suite
(e.g., private holdouts, counterfactual traps, or regression packs mined from prior
training runs) through ``scripts/benchmark_outcomes.py`` and ``scripts/benchmark_hardest.py``
across both ``fast-*`` engines and stock MLX HuggingFace baselines without committing
private datasets or domain-specific strings into the repository.

Expected JSONL row schema:
  - ``id`` (str, required): unique item identifier
  - ``prompt`` (str, required): user prompt containing the document/input text
  - ``schema`` (dict, required): JSON Schema object for structured output validation
  - ``gold`` (dict, required): gold reference JSON object
  - ``system_prompt`` (str | None, optional): system prompt for the item
  - ``exact_fields`` (list[str], optional): dot-path or top-level fields scored by exact match
  - ``tuple_fields`` (list[str], optional): fields that must ALL match gold for exact-tuple credit
  - ``grounding_fields`` (list[str], optional): string or list-of-quote dot-paths that must appear
    verbatim (case/whitespace-normalized) inside ``source_text`` (or ``prompt``) when non-null
  - ``source_text`` (str, optional): canonical document text for verbatim span grounding checks
  - ``difficulty_tier`` (str, optional): e.g. ``easy`` | ``medium`` | ``hard`` | ``counterfactual``
  - ``stratum`` (str, optional): category/genre label for per-stratum breakdown
  - ``prior_failure_count`` (int, optional): number of prior models/runs that failed this item
  - ``prior_models_failed`` (list[str], optional): labels of prior runs that failed this item

Pure CPU / zero MLX imports.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

from .structured import (
    evaluate_structured_extraction,
    validate_against_jsonschema,
)

EXTERNAL_STRUCTURED_ENV_VAR = "FAST_SILICON_EXTERNAL_EVAL_JSONL"
_WS_RE = re.compile(r"\s+")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model output (stripping markdown fences if present)."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    for cand in (txt, *(_FENCE_RE.findall(txt) or ())):
        c = cand.strip()
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    start = txt.find("{")
    end = txt.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(txt[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _norm_scalar(val: Any) -> Any:
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        return _norm_ws(val).lower()
    if isinstance(val, list):
        return [_norm_scalar(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _norm_scalar(v) for k, v in sorted(val.items())}
    return val


def _get_field_values(obj: Any, path: str) -> list[Any]:
    """Resolve dot-path (supporting ``[]`` list wildcard, e.g. ``date_spans[].quote``)."""
    parts = [p for p in path.split(".") if p]
    cur: list[Any] = [obj]
    for part in parts:
        nxt: list[Any] = []
        is_list = part.endswith("[]")
        key = part[:-2] if is_list else part
        for node in cur:
            if not isinstance(node, Mapping) or key not in node:
                continue
            val = node[key]
            if is_list:
                if isinstance(val, list):
                    nxt.extend(val)
            else:
                nxt.append(val)
        cur = nxt
        if not cur:
            break
    return cur


def _check_verbatim_grounding(
    pred: Mapping[str, Any],
    grounding_fields: Sequence[str],
    source_text: str,
) -> tuple[int, int]:
    """Return ``(grounded_ok, checked_count)`` for non-null predicted verbatim quote fields."""
    if not grounding_fields or not source_text:
        return 0, 0
    src_norm = _norm_ws(source_text).lower()
    ok = 0
    total = 0
    for field_path in grounding_fields:
        for val in _get_field_values(pred, field_path):
            if val is None:
                continue
            if isinstance(val, str):
                q = _norm_ws(val).lower()
                if not q:
                    continue
                total += 1
                if q in src_norm:
                    ok += 1
    return ok, total


def load_external_structured_eval(
    path: str | Path,
    *,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    """Load and validate an external structured-extraction JSONL evaluation pack."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"External structured eval JSONL not found: {p}")

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {p}:{lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {p}:{lineno}")
            iid = str(obj.get("id", "")).strip()
            if not iid or iid in seen_ids:
                raise ValueError(f"Missing or duplicate item id at {p}:{lineno}")
            if not isinstance(obj.get("prompt"), str) or not obj["prompt"].strip():
                raise ValueError(f"Missing prompt for item {iid!r} at {p}:{lineno}")
            if not isinstance(obj.get("schema"), dict):
                raise ValueError(f"Missing JSON schema dict for item {iid!r} at {p}:{lineno}")
            if not isinstance(obj.get("gold"), dict):
                raise ValueError(f"Missing gold JSON dict for item {iid!r} at {p}:{lineno}")
            seen_ids.add(iid)
            items.append(obj)
            if max_items is not None and len(items) >= int(max_items):
                break
    if not items:
        raise ValueError(f"External structured eval JSONL contains zero rows: {p}")
    return items


def evaluate_external_structured_eval(
    items: Sequence[Mapping[str, Any]],
    raw_outputs: Sequence[str],
    *,
    finish_reasons: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Deterministically score predictions on an external structured-extraction pack."""
    if len(items) != len(raw_outputs):
        raise ValueError(f"Item/output length mismatch: {len(items)} vs {len(raw_outputs)}")
    if not items:
        return {
            "n_items": 0,
            "valid_rate": 0.0,
            "valid_json_rate": 0.0,
            "valid_schema_rate": 0.0,
            "exact_tuple_acc": 0.0,
            "exact_field_acc": 0.0,
            "grounding_rate": 1.0,
            "effective_score_mean": 0.0,
            "per_item_valid": [],
            "per_item_scores": [],
        }

    per_valid: list[bool] = []
    per_scores: list[float] = []
    n_valid_json = 0
    n_valid_schema = 0
    tuple_hits: list[float] = []
    field_accs: list[float] = []
    per_field_hits: dict[str, list[float]] = defaultdict(list)
    by_tier: dict[str, list[float]] = defaultdict(list)
    by_stratum: dict[str, list[float]] = defaultdict(list)
    prior_fail_scores: list[float] = []
    prior_fail_tuples: list[float] = []
    tot_ground_ok = 0
    tot_ground_checked = 0
    n_trunc = 0

    for idx, (item, raw_out) in enumerate(zip(items, raw_outputs)):
        if finish_reasons is not None and idx < len(finish_reasons) and finish_reasons[idx] == "length":
            n_trunc += 1
        pred = _extract_json_object(raw_out)
        valid_json = isinstance(pred, dict)
        if valid_json:
            n_valid_json += 1

        schema = item["schema"]
        schema_res = validate_against_jsonschema(pred, schema) if valid_json else False
        valid_schema = bool(schema_res[0] if isinstance(schema_res, tuple) else schema_res)
        if valid_schema:
            n_valid_schema += 1

        gold = item["gold"]
        exact_fields = [str(f) for f in (item.get("exact_fields") or ())]
        tuple_fields = [str(f) for f in (item.get("tuple_fields") or ())]
        grounding_fields = [str(f) for f in (item.get("grounding_fields") or ())]
        source_text = str(item.get("source_text") or item.get("prompt") or "")

        if not valid_schema or not isinstance(pred, dict):
            score = 0.0
            tuple_hit = 0.0
            f_acc = 0.0
            for f in exact_fields:
                per_field_hits[f].append(0.0)
        else:
            if exact_fields:
                matches: list[float] = []
                for f in exact_fields:
                    g_vals = _get_field_values(gold, f)
                    p_vals = _get_field_values(pred, f)
                    g_v = _norm_scalar(g_vals[0] if g_vals else None)
                    p_v = _norm_scalar(p_vals[0] if p_vals else None)
                    hit = 1.0 if g_v == p_v else 0.0
                    matches.append(hit)
                    per_field_hits[f].append(hit)
                f_acc = float(sum(matches) / len(matches))
            else:
                # Fallback to standard structured extraction grounded F1 when exact_fields is unspecified
                fallback_item = {
                    "id": item["id"],
                    "document": source_text,
                    "schema": schema,
                    "gold": gold,
                }
                fb = evaluate_structured_extraction([fallback_item], [raw_out])
                f_acc = float(fb["per_item_scores"][0]) if fb.get("per_item_scores") else 0.0

            if tuple_fields:
                all_ok = True
                for tf in tuple_fields:
                    g_vals = _get_field_values(gold, tf)
                    p_vals = _get_field_values(pred, tf)
                    if _norm_scalar(g_vals[0] if g_vals else None) != _norm_scalar(p_vals[0] if p_vals else None):
                        all_ok = False
                        break
                tuple_hit = 1.0 if all_ok else 0.0
            else:
                tuple_hit = 1.0 if f_acc >= 0.9999 else 0.0

            g_ok, g_chk = _check_verbatim_grounding(pred, grounding_fields, source_text)
            tot_ground_ok += g_ok
            tot_ground_checked += g_chk
            g_rate = (g_ok / float(g_chk)) if g_chk > 0 else 1.0

            if tuple_fields:
                score = round(0.50 * tuple_hit + 0.35 * f_acc + 0.15 * g_rate, 6)
            else:
                score = round(0.85 * f_acc + 0.15 * g_rate, 6)

        per_valid.append(valid_schema)
        per_scores.append(score)
        tuple_hits.append(tuple_hit)
        field_accs.append(f_acc)

        tier = str(item.get("difficulty_tier") or "unspecified")
        by_tier[tier].append(score)
        stratum = str(item.get("stratum") or "")
        if stratum:
            by_stratum[stratum].append(score)
        if int(item.get("prior_failure_count") or 0) > 0:
            prior_fail_scores.append(score)
            prior_fail_tuples.append(tuple_hit)

    n = len(items)
    out: dict[str, Any] = {
        "n_items": n,
        "valid_rate": round(n_valid_schema / float(n), 6),
        "valid_json_rate": round(n_valid_json / float(n), 6),
        "valid_schema_rate": round(n_valid_schema / float(n), 6),
        "exact_tuple_acc": round(float(np.mean(tuple_hits)), 6),
        "exact_field_acc": round(float(np.mean(field_accs)), 6),
        "grounding_rate": round(tot_ground_ok / float(tot_ground_checked), 6) if tot_ground_checked > 0 else 1.0,
        "grounding_checked_quotes": tot_ground_checked,
        "truncated_count": n_trunc,
        "effective_score_mean": round(float(np.mean(per_scores)), 6),
        "per_field_accuracy": {
            f: round(float(np.mean(vals)), 4) for f, vals in sorted(per_field_hits.items()) if vals
        },
        "by_difficulty_tier": {
            t: {"n": len(vals), "score": round(float(np.mean(vals)), 4)}
            for t, vals in sorted(by_tier.items())
        },
        "by_stratum": {
            s: {"n": len(vals), "score": round(float(np.mean(vals)), 4)}
            for s, vals in sorted(by_stratum.items())
        },
        "prior_failure_slice": {
            "n": len(prior_fail_scores),
            "score": round(float(np.mean(prior_fail_scores)), 4) if prior_fail_scores else None,
            "exact_tuple_acc": round(float(np.mean(prior_fail_tuples)), 4) if prior_fail_tuples else None,
        },
        "per_item_valid": per_valid,
        "per_item_scores": per_scores,
    }
    return out
