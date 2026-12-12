"""Identity of the cases and weight adapters actually used by a benchmark worker."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re
from importlib import import_module
from typing import Any


def fingerprint(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), default=str,
                                     allow_nan=False).encode()).hexdigest()


def case_identity(
    label: str, suite_id: str, backend: str, guidance: str,
    **datasets: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Follow the scorer's concatenation order, keeping related cases grouped."""
    items, sources, slices = [], [], []
    for dataset, rows in datasets.items():
        for row in rows:
            key = row.get("id")
            # Do not silently manufacture positional IDs for missing cases.
            item = "" if key is None else str(key).strip()
            source = next(
                (row[k] for k in ("source_id", "document_id", "template_id")
                 if row.get(k) is not None),
                item,
            )
            if row.get("document") and source == item:
                source = hashlib.sha256(str(row["document"]).encode()).hexdigest()
            items.append(item)
            sources.append(f"{dataset}/{source}" if str(source).strip() else "")
            slices.append(dataset)
    return {
        "arm_label": label,
        "suite_id": suite_id,
        "backend": backend,
        "guidance": guidance,
        "item_ids": items,
        "source_ids": sources,
        "slice_ids": slices,
    }


def _discover_layers(codec, directory):
    # These imports initialize MLX. They are deliberately deferred to the worker.
    module = "e8_lattice" if codec == "e8" else f"{codec}_io"
    reader = getattr(import_module(f"fast_shared.{module}"), f"discover_{codec}_layer_files")
    return sorted(reader(directory).layer_files)


def load_checked_qwen4(engine_cls, options):
    """Reject colliding overlays before load and partial installations before scoring."""
    expected = {}
    occupied = set()
    for codec in ("e8", "l5", "xort"):
        directory = options.get(f"{codec}_dir")
        if directory is None:
            continue
        layers = _discover_layers(codec, directory)
        if not layers:
            raise ValueError(f"empty {codec} overlay")
        overlap = occupied.intersection(layers)
        if overlap:
            raise ValueError(f"conflicting {codec} overlay on layers {sorted(overlap)}")
        occupied.update(layers)
        expected[codec] = layers

    engine = engine_cls(**options)
    try:
        installed = {}
        for codec in ("e8", "l5", "xort"):
            stats = getattr(engine.model, f"_{codec}_load_stats", None) or {}
            layers = (getattr(engine, "_xort_installed_layers", ()) if codec == "xort"
                      else stats.get(f"loaded_{codec}_layers", ()))
            if layers:
                installed[codec] = sorted(layers)
        if expected != installed:
            raise ValueError(f"weight overlay mismatch: expected {expected}, installed {installed}")
        return engine, installed
    except BaseException:
        engine.close()
        raise


TOOL_CHECK = "exact-json-arguments-v1"


def tool_response(raw):
    """Preserve amounts exactly and reject ambiguity in constrained JSON responses."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    def invalid(value):
        raise ValueError(value)

    if not isinstance(raw, str):
        raise ValueError("expected JSON text")
    obj = json.loads(raw, object_pairs_hook=unique, parse_float=Decimal, parse_constant=invalid)
    if not isinstance(obj, dict) or list(obj) != ["tool_calls"] or not isinstance(obj["tool_calls"], list):
        raise ValueError("invalid tool response")
    return obj["tool_calls"]


def _safe_arguments(row, raw):
    from fast_shared.outcome_eval.structured import check_bfcl_ast_match

    try:
        calls = tool_response(raw)
    except (ValueError, RecursionError, InvalidOperation):
        return False
    if not calls:
        return True  # Missed calls still lose public task credit.
    functions = row.get("functions") or []
    declared = {fn["name"] for fn in functions}
    if any(not isinstance(c, dict) or c.keys() != {"name", "arguments"}
           or not isinstance(c["name"], str) or c["name"] not in declared
           or not isinstance(c["arguments"], dict) for c in calls):
        return False
    return check_bfcl_ast_match(
        [(c["name"], c["arguments"]) for c in calls], row.get("ground_truth") or [], functions,
        is_irrelevance=row.get("is_irrelevance", row.get("split") == "irrelevance"),
        exact_arguments=True,
    )


def critical_cases(examples, outputs, tool_items, tool_outputs):
    """Flag supplied wrong values and wrong calls. Omissions also affect task scores."""
    from fast_shared.outcome_eval.structured import _strip_json_fences

    def changed(pred, gold):
        if pred is None:
            return False
        if isinstance(pred, dict) and isinstance(gold, dict):
            return any(changed(value, gold.get(key)) for key, value in pred.items())
        if isinstance(pred, list) and isinstance(gold, list):
            return any(changed(v, gold[i] if i < len(gold) else None) for i, v in enumerate(pred))
        return isinstance(pred, bool) != isinstance(gold, bool) or pred != gold

    failed = {"liquidai_extraction": [], "bfcl_v3": []}
    for row, raw in zip(examples, outputs, strict=True):
        gold = row["extraction"]
        try:
            pred = json.loads(_strip_json_fences(raw))
        except ValueError:
            continue  # invalid outputs already receive zero task credit
        if changed(pred, json.loads(gold) if isinstance(gold, str) else gold):
            failed["liquidai_extraction"].append(str(row["id"]))
    for row, raw in zip(tool_items, tool_outputs, strict=True):
        if not _safe_arguments(row, raw):
            failed["bfcl_v3"].append(str(row["id"]))
    return {name: cases for name, cases in failed.items()
            if (examples if name == "liquidai_extraction" else tool_items)}


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _phase_peaks(row):
    phases = row.get("diagnostics", {}).get("memory_phases", {})
    return [phase.get("four_bucket_v6", {}).get("peak_combined_with_model_mapped_bytes")
            if phase.get("mapped_available") is True else None for phase in phases.values()]


def record_peaks(records, lifetime_bytes):
    """One isolated engine per arm. Carry the maximum through close to every suite."""
    peaks = [lifetime_bytes]
    for row in records:
        memory = row.get("memory_4bucket_gb") or {}
        if memory.get("mapped_available") is not True:
            return
        peaks.append(memory.get("peak_combined_with_model_mapped_bytes"))
        peaks.extend(_phase_peaks(row))
    if all(_integer(v) and v > 0 for v in peaks):
        for row in records:
            row.update(peak_bytes=max(peaks), close_lifetime_bytes=lifetime_bytes)


def execution_issue(row, manifest):
    """Check the captured run before allowing an offline ranking, including on replay."""
    if row.get("package") != "fast-qwen4" or row.get("suite_id") != "cat4":
        return "ranking requires a supported extraction and tool-use execution trace"
    diag, config = row.get("diagnostics"), row.get("worker_config")
    if not isinstance(diag, dict) or not isinstance(config, dict):
        return "missing execution diagnostics"
    expected = manifest.get("execution", {}).get(row.get("config_label"))
    if not isinstance(expected, dict):
        return "missing frozen execution settings"
    if not diag.get("inputs_hash") or diag["inputs_hash"] != manifest.get("inputs_hash"):
        return "input or reference answer drift"
    if not diag.get("output_hash") or diag.get("num_mask_fallbacks") != 0:
        return "missing output or grammar fallback"
    if (diag.get("fp32_router") is not config.get("fp32_router") or config.get("fp32_router") is None
            or config.get("mtp") not in ("off", "on")
            or diag.get("effective_mtp_loaded") is not (config["mtp"] == "on")):
        return "router or prediction setting changed"
    if diag.get("device_guard_tripped") is not False or diag.get("device_guard_armed") is not True:
        return "missing or tripped device guard"
    if manifest.get("tool_check") != TOOL_CHECK or diag.get("tool_check") != TOOL_CHECK:
        return "missing or changed exact tool argument check"
    cases = diag.get("critical_case_ids")
    if (not isinstance(cases, dict) or not all(isinstance(v, list) for v in cases.values())
            or {k: len(v) for k, v in cases.items()} != diag.get("critical_substitutions")):
        return "missing critical substitution evidence"
    outputs, ids, names = diag.get("case_outputs"), row.get("item_ids"), diag.get("slice_ids")
    if (not isinstance(outputs, list) or not isinstance(ids, list) or not isinstance(names, list)
            or len(outputs) != len(ids) or len(names) != len(ids)
            or not all(isinstance(text, str) for text in outputs)
            or fingerprint(outputs) != diag["output_hash"]):
        return "missing or changed case outputs"
    if (cases.keys() != set(names) or any(len(set(flagged)) != len(flagged)
            or not set(flagged) <= {item for item, capability in zip(ids, names) if capability == name}
            for name, flagged in cases.items())):
        return "critical case identities do not match the capability"
    memory = row.get("memory_4bucket_gb") or {}
    if not {"after_load", "after_warmup", "after_workload"} <= diag.get("memory_phases", {}).keys():
        return "missing memory phases"
    raw = [memory.get("peak_combined_with_model_mapped_bytes"), row.get("close_lifetime_bytes"), *_phase_peaks(row)]
    if (memory.get("mapped_available") is not True or any(not _integer(x) or x <= 0 for x in raw)
            or row.get("peak_bytes") != max(raw)):
        return "missing or inconsistent exact peak"
    layers = expected.get("layers")
    overlays = expected.get("overlays")
    if (not _integer(layers) or layers <= 0 or not isinstance(overlays, dict)
            or overlays != diag.get("installed_overlays")
            or set(overlays) != {k for k in ("e8", "l5", "xort") if config.get(k + "_dir")}):
        return "weight coverage mismatch"
    if overlays and (set(expected.get("pack_hashes", {})) != set(overlays)
                     or expected["pack_hashes"] != row.get("pack_hashes")):
        return "expert pack drift"
    codecs = {}
    for codec, indices in overlays.items():
        if not isinstance(indices, list) or not indices:
            return "empty expert coverage"
        for i in indices:
            if not _integer(i) or not 0 <= i < layers or i in codecs:
                return "invalid expert coverage"
            codecs[i] = codec
    traces = diag.get("executions")
    if not isinstance(traces, list) or len(traces) != len(set(diag.get("slice_ids", []))) or not traces:
        return "missing generation trace"
    digests = manifest.get("request_digests")
    if (not isinstance(digests, list) or len(digests) != len(traces)
            or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in digests)):
        return "missing frozen generation inputs"
    for trace, digest in zip(traces, digests, strict=True):
        if not isinstance(trace, dict) or trace.get("errors") != [] or trace.get("fallbacks") != []:
            return "execution error or fallback"
        if trace.get("request_digest") != digest:
            return "rendered prompt, schema or decoding settings changed"
        wired = trace.get("wired_limit_bytes")
        if not _integer(wired) or not 0 < wired <= manifest["capacity_bytes"] * 80 // 100:
            return "invalid wired limit"
        if (trace.get("cold_expert_offload_ratio") != expected.get("offload_ratio")
                or expected.get("offload_ratio") is None):
            return "offload settings changed"
        if not trace.get("admissions") or not trace.get("dispatch"):
            return "missing admission or dispatch"
        for event in trace["admissions"]:
            slots = config.get("batch_size")
            if not _integer(slots) or slots <= 0 or any(
                not _integer(event.get(k)) or event[k] != slots
                for k in ("requested_slots", "configured_slots", "post_governor_slots", "active_slots")
            ):
                return "requested slots not exercised"
            for key in ("kv_mode", "indexer_mode", "gdn_state_mode"):
                if config.get(key) in (None, "auto") or event.get(key) != config[key]:
                    return "unplanned cache or state precision"
            if not event.get("gdn_layers") or set(event["gdn_layers"].values()) != {config["gdn_state_mode"]}:
                return "unplanned recurrent layer precision"
        seen = {}
        for event in trace["dispatch"]:
            layer, phase = event.get("layer"), event.get("phase")
            if (not _integer(layer) or not 0 <= layer < layers or phase not in ("prefill", "decode")
                    or event.get("codec") != codecs.get(layer, "native")
                    or event.get("backend") not in ("mlx", "metal", "simdgroup", "nax")
                    or event["backend"] not in expected.get("backends", [])
                    or not _integer(event.get("calls")) or event["calls"] <= 0 or not event.get("path")):
                return "unverified codec or backend dispatch"
            seen.setdefault((phase, layer), set()).add(event.get("projection"))
        if len(seen) != layers * 2 or any(
            "switch" not in projections and projections != {"gate_up_proj", "down_proj"}
            for projections in seen.values()
        ):
            return "incomplete layer dispatch"
    return None
