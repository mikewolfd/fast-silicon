"""Release decisions for one frozen workload slice from benchmark_outcomes.

The regular benchmark verdict is useful for development. Qualification also
needs a baseline calibration, complete repeat data and sufficient precision.
"""

from __future__ import annotations

from contextlib import contextmanager
from itertools import zip_longest
import math
import shlex
from threading import Event, Thread

import numpy as np

from fast_shared.bench import sample_host_swap_used_mib
from fast_shared.outcome_eval.metrics import evaluate_memory_gate, evaluate_promotion_gates
from fast_shared.runtime_lessons import sample_host_memory


HOST_FRACTION = 0.78


@contextmanager
def monitor_wired():
    """Sample machine-wide wired memory in the parent of an isolated worker."""
    swap_start = sample_host_swap_used_mib()
    stop = Event()
    evidence = {"samples": 0, "unavailable": 0, "peak_fraction": None}

    def sample():
        try:
            snap = sample_host_memory()
            if snap.wired_bytes is not None and snap.host_mem_bytes > 0:
                fraction = snap.wired_bytes / snap.host_mem_bytes
                evidence["peak_fraction"] = max(fraction, evidence["peak_fraction"] or 0)
                evidence["samples"] += 1
                return
        except OSError:
            pass
        evidence["unavailable"] += 1

    def poll():
        while not stop.wait(0.25):
            sample()

    sample()
    thread = Thread(target=poll, name="workload-wired", daemon=True)
    thread.start()
    try:
        yield evidence
    finally:
        stop.set()
        thread.join()
        sample()
        swap_end = sample_host_swap_used_mib()
        evidence["swap_delta_mib"] = (
            None if swap_start is None or swap_end is None else round(swap_end - swap_start, 2)
        )


def hard_failure(records, wired, host_mem, lock_info):
    """Stop before another leg on a known error or a measured memory violation."""
    if (
        (wired.get("peak_fraction") or 0) > HOST_FRACTION
        or (wired.get("swap_delta_mib") or 0) > 0
        or (lock_info and (lock_info.get("swap_delta_mib") or 0) > 0)
    ):
        return True
    for row in records:
        diag = row.get("diagnostics") or {}
        memory_ok, _, _, _ = evaluate_memory_gate(
            row.get("memory_4bucket_gb"),
            host_mem_gb=host_mem,
            max_host_fraction=HOST_FRACTION,
            device_guard_tripped=bool(diag.get("device_guard_tripped")),
        )
        if (
            row.get("gate_verdict") != "PASS"
            or row.get("status") != "ok"
            or row.get("verdict", "PASS") != "PASS"
            or not memory_ok
            or diag.get("repeat_loop_count")
            or any(v is False for v in row.get("per_item_valid") or [])
        ):
            return True
    return not records


def lost_passing_cases(baseline, candidate):
    """Report regressions on matched cases before another repeat can hide them."""
    ids = (baseline.get("diagnostics") or {}).get("item_ids") or [baseline.get("case")]
    left = baseline.get("per_item_effective_scores") or []
    right = candidate.get("per_item_effective_scores") or []
    # Coverage validation reports missing items separately.
    return [case for case, x, y in zip(ids, left, right) if x == 1 and y != 1]


def _integer(value):
    """JSON booleans are not counts, token IDs or batch widths."""
    return isinstance(value, int) and not isinstance(value, bool)


def greedy_parity(pairs, *, scenario):
    """Consume matched off/on observations lazily. Stop at the first differing token."""
    documents = set()
    tokens = 0
    longest = 0
    for pair in pairs:
        source = pair["document_id"]
        a, b = pair["off"], pair["on"]
        for index, (expected, actual) in enumerate(zip_longest(a, b)):
            if expected != actual:
                return {
                    "verdict": "FAIL",
                    "case": pair["case"],
                    "token_index": index,
                    "expected": expected,
                    "actual": actual,
                    "off_top2": pair.get("off_top2", {}).get(str(index)),
                    "on_top2": pair.get("on_top2", {}).get(str(index)),
                }
        if not a or not source or any(not _integer(t) or t < 0 for seq in (a, b) for t in seq):
            raise ValueError("expected a source ID and two nonempty sequences of token IDs")
        if source not in documents:
            tokens += len(a)
            documents.add(source)
            longest = max(longest, len(a))
    enough = tokens >= 30_000 and len(documents) >= 2
    if scenario in ("verbatim-transcription", "layout-conversion"):
        enough &= longest >= 1024
    return {
        "verdict": "PASS" if enough else "UNRESOLVED",
        "documents": len(documents),
        "tokens": tokens,
        "longest": longest,
    }


def _interval(a, b, *, pooled_tail=False):
    """Bootstrap paired ABBA cycles. Cases and the two repeats stay inside their blocks."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(a > 0) and np.all(b > 0)):
        raise ValueError("ratio needs finite positive observations")
    cycles = len(a) // 2
    rng = np.random.default_rng(42)
    blocks = rng.integers(cycles, size=(4000, cycles))

    def distribution(values):
        if not pooled_tail:
            means = values.reshape(cycles, 2).mean(axis=1)
            return np.mean(values), means[blocks].mean(axis=1), values
        # Compute p95 across requests in each resample, never the mean of leg p95s.
        # Limit the temporary array for large slices.
        by_cycle = values.reshape(cycles, -1)
        chunk = max(1, 250_000 // values.size)
        resampled = np.concatenate(
            [np.quantile(by_cycle[blocks[i : i + chunk]], 0.95, axis=(1, 2)) for i in range(0, len(blocks), chunk)]
        )
        return np.quantile(values, 0.95), resampled, np.quantile(values, 0.95, axis=1)

    left, boots_a, legs_a = distribution(a)
    right, boots_b, legs_b = distribution(b)
    lo, hi = np.quantile(boots_b / boots_a, [0.025, 0.975])
    spread = max(float(np.ptp(x) / np.mean(x)) for x in (legs_a, legs_b))
    return {"ratio": float(right / left), "ci95": [float(lo), float(hi)], "spread": spread}


def _positive(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def assess_slice(report, *, calibration=False):
    """Evaluate a complete measured slice. Call only after expected-ID validation."""
    spec = report["expected_manifest"]["qualification"]
    metric = spec["metric"]
    if metric not in ("throughput", "interactive", "control"):
        raise ValueError("metric must be throughput, interactive or control")
    if not _integer(spec["max_cycles"]) or spec["max_cycles"] < 1:
        raise ValueError("expected a positive cycle budget")
    if spec.get("phase") not in ("cold", "warm"):
        raise ValueError("freeze a cold or warm slice before qualification")
    checks = {}
    failed, unknown, unresolved, confirm = [], [], [], []
    result = {
        "checks": checks,
        "failures": failed,
        "unverified": unknown,
        "unresolved": unresolved,
        "confirm": confirm,
    }
    if report.get("coverage_errors"):
        failed.extend(report["coverage_errors"])
    if report.get("smoke") or spec.get("held_out") is not True:
        unknown.append("independent held-out run required")
    if report.get("quiescence_warnings_start") or report.get("quiescence_warnings_end"):
        unresolved.append("machine was contended")
    swap = report.get("lock_telemetry", {}).get("swap_delta_mib")
    if type(swap) not in (int, float) or not math.isfinite(swap):
        unknown.append("swap delta missing")
    elif swap > 0:
        failed.append("swap grew")
    host = report["environment"].get("mem_gb")
    if not _positive(host):
        unknown.append("measured memory capacity missing")
        host = None
    rows = report["results"]
    if len(rows) != 2 or {r["arm"] for r in rows} != {"baseline", "candidate"}:
        raise ValueError("qualify one baseline and candidate slice at a time")
    arms = {r["arm"]: sorted(r["child_records"], key=lambda c: (c["cycle"], c["repeat"])) for r in rows}
    a, b = arms["baseline"], arms["candidate"]
    cycles = len(a) // 2
    expected = [(i + 1, j) for i in range(cycles) for j in (1, 2)]
    if not cycles or any([(r["cycle"], r["repeat"]) for r in arm] != expected for arm in (a, b)):
        raise ValueError("incomplete ABBA cycles")
    if cycles < 3:
        unresolved.append("fewer than three cycles")
    if cycles > spec["max_cycles"]:
        failed.append("run exceeded the frozen budget")
    latency = metric == "interactive" or spec.get("first_output", False)
    rates, first, tail = ([], []), ([], []), ([], [])
    widths = set()
    for side, arm in enumerate((a, b)):
        total = 0
        for r in arm:
            tag = f"{r['arm']} cycle {r['cycle']} repeat {r['repeat']}"
            diag = r["diagnostics"]
            wired = diag.get("wired", {})
            if not _positive(wired.get("peak_fraction")) or wired.get("unavailable") or wired.get("samples", 0) < 2:
                unknown.append(f"{tag} wired memory missing")
            elif wired["peak_fraction"] > HOST_FRACTION:
                failed.append(f"{tag} wired memory exceeded 78%")
            swap_delta = wired.get("swap_delta_mib")
            if type(swap_delta) not in (int, float) or not math.isfinite(swap_delta):
                unknown.append(f"{tag} checked swap samples missing")
            elif swap_delta > 0:
                failed.append(f"{tag} swap grew")
            if not _positive((r.get("memory_4bucket_gb") or {}).get("combined_with_model_mapped_gb")):
                unknown.append(f"{tag} combined memory missing")
            if diag.get("device_guard_tripped") is not False:
                (failed if diag.get("device_guard_tripped") else unknown).append(f"{tag} device guard")
            n, seconds = r["n_items"], r["wall_sec"]
            if not _positive(seconds) or not _positive(n):
                raise ValueError(f"{tag} invalid duration or sample count")
            count = diag.get("request_count")
            width = diag.get("batch_size")
            if not _integer(count) or not 0 < count <= n or not _integer(width) or width < 1:
                unknown.append(f"{tag} request count or batch size missing")
                count = 0
            else:
                widths.add(width)
            phase = diag.get("phase")
            if phase is None:
                unknown.append(f"{tag} warmup behavior unavailable")
            elif phase != spec["phase"]:
                failed.append(f"{tag} warmup differs from plan")
            if count < 30 or seconds < 30:
                unresolved.append(f"{tag} below 30 requests or 30 seconds")
            total += count
            scores = r["per_item_effective_scores"]
            valid = r.get("per_item_valid")
            if valid is None:
                unknown.append(f"{tag} missing item validity")
            elif (
                len(valid) != n
                or any(not isinstance(v, bool) for v in valid)
                or sum(valid) != r["n_valid"]
                or any(not v and x != 0 for v, x in zip(valid, scores))
            ):
                failed.append(f"{tag} inconsistent validity or credit")
            if valid is not None and not all(valid):
                failed.append(f"{tag} invalid observation")
            complete = diag.get("per_item_complete")
            if complete is not None:
                if len(complete) != n or any(c is False for c in complete):
                    failed.append(f"{tag} incomplete observation")
                elif any(c is not True for c in complete):
                    unknown.append(f"{tag} missing completion status")
            if len(scores) != n or not all(
                type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in scores
            ):
                raise ValueError(f"{tag} invalid item scores")
            rates[side].append(sum(scores) / seconds)
            if latency:
                times = diag.get("first_useful_seconds", [])
                if len(times) != count or not count or not all(_positive(t) and t <= seconds for t in times):
                    unknown.append(f"{tag} first useful output unavailable")
                else:
                    first[side].append(float(np.mean(times)))
                    tail[side].append(times)
        if latency and total < 200:
            unresolved.append("fewer than 200 requests per arm for p95")
    if len(widths) > 1 or ("batch_size" in spec and widths and widths != {spec["batch_size"]}):
        failed.append("batch size changed")
    for left, right in zip(a, b, strict=True):
        if left["diagnostics"]["item_ids"] != right["diagnostics"]["item_ids"]:
            failed.append("different case order")
        if any(x and not y for x, y in zip(left.get("per_item_valid", []), right.get("per_item_valid", []))):
            failed.append("lost a valid case")
        for case in lost_passing_cases(left, right):
            failed.append(f"lost a passing case {case!r}")
        for record in (left, right):
            if (
                record["status"] != "ok"
                or record["gate_verdict"] != "PASS"
                or record.get("verdict", "PASS") != "PASS"
            ):
                failed.append("failed child record")
            gate = evaluate_promotion_gates(
                left, record, host_mem_gb=host, max_host_fraction=HOST_FRACTION, min_eot_ratio=0.0
            )
            if gate.verdict != "PASS":
                (failed if gate.verdict == "FAIL" else unresolved).extend(gate.reasons or [gate.verdict])

    def check(name, pair, lower=None, upper=None, margin=0.02, pooled_tail=False):
        if min(map(len, pair)) < cycles * 2 or (not pooled_tail and min(map(min, pair)) <= 0):
            unknown.append(f"{name} insufficient usable outcomes")
            return
        info = checks[name] = _interval(*pair, pooled_tail=pooled_tail)
        lo, hi = info["ci95"]
        if info["spread"] > margin / 2:
            unresolved.append(f"{name} spread exceeds half the decision margin")
        elif (lower is not None and hi < lower) or (upper is not None and lo > upper):
            (unresolved if calibration else confirm).append(name)
        elif (lower is not None and lo < lower) or (upper is not None and hi > upper):
            unresolved.append(f"{name} interval crosses threshold")

    if calibration:
        check("throughput", rates, lower=0.99, upper=1.01)
    elif metric == "throughput":
        check("throughput", rates, lower=1.10, margin=0.10)
    else:
        check("throughput", rates, lower=0.98)
    if latency:
        if calibration:
            check("p95_first_useful", tail, lower=0.99, upper=1.01, pooled_tail=True)
            check("first_useful", first, lower=0.99, upper=1.01)
        else:
            check("p95_first_useful", tail, upper=1.05, margin=0.05, pooled_tail=True)
            if metric == "interactive":
                check("first_useful", first, upper=0.90, margin=0.10)
    result["verdict"] = (
        "FAIL" if failed else "UNVERIFIED" if unknown else "UNRESOLVED" if unresolved or confirm else "PASS"
    )
    return result


def _observed_change(leg, changed, requested):
    """Return observed values, never treat the requested flags themselves as observations."""
    diag = leg["diagnostics"]
    actual = diag.get("effective_options", {})
    values = {}
    for key in sorted(changed):
        if key == "speculative" and "per_item_speculative_mode" in diag:
            modes = diag["per_item_speculative_mode"]
            backends = diag.get("per_item_backend", [])
            counts = diag.get("per_item_drafted_tokens", [])
            if any(len(items) != leg["n_items"] for items in (modes, backends, counts)):
                return None
            if any(not b or not m or not _integer(n) or n < 0 for b, m, n in zip(backends, modes, counts)):
                return None
            if requested[key] != "auto" and any(mode != requested[key] for mode in modes):
                return None
            if requested[key] == "off" and any(counts):
                raise ValueError("drafting observed while disabled")
            values[key] = [count > 0 for count in counts]
        else:
            value = actual.get(key)
            if value is None or (isinstance(value, str) and value.strip().lower() in ("", "auto", "unknown")):
                return None
            if isinstance(value, (dict, list)) or (isinstance(value, float) and not math.isfinite(value)):
                return None
            if requested[key] not in ("auto", None) and value != requested[key]:
                return None
            values[key] = actual[key]
    return values


def qualify(manifest, calibration, trial, *, confirmation=None, parity=None, deterministic=None, parse_flags=None):
    """Combine measured evidence for one slice. Never change a product default."""
    from .workloads import ID_FIELDS, REQUIRED_BASELINES, coverage_errors, validate_manifest

    validate_manifest(manifest)
    expected = manifest["expected"]
    spec = manifest["qualification"]
    if len({tuple(row[k] for k in ID_FIELDS[:7]) for row in expected}) != 1:
        raise ValueError("native qualification requires one model, route, chip and option pair")
    if parse_flags is None:
        from scripts.benchmark_outcomes import _parse_extra_flags as parse_flags

    if not isinstance(spec.get("lossless_drafting"), bool):
        raise ValueError("explicitly specify whether drafting claims lossless output")
    try:
        options = [
            vars(parse_flags(shlex.split(spec[key]), strict=True)) for key in ("baseline_flags", "candidate_flags")
        ]
    except SystemExit as exc:
        raise ValueError("invalid workload settings") from exc
    changed = {key for key in options[0] if options[0][key] != options[1][key]}
    if not changed:
        raise ValueError("candidate settings must differ from the native baseline")
    scenario = expected[0]["scenario"]
    cases = {row["case"] for row in expected}
    failures, gaps = [], []
    output = {"failures": failures, "unverified": gaps}
    reports = {"calibration": calibration, "trial": trial}
    if confirmation is not None:
        reports["confirmation"] = confirmation
    last_time = 0
    fixed_width = None
    fixed_backends = {}
    fixed_order = None
    calibrated_passes = set()
    planned_order = list("ABBA") * len({row["cycle"] for row in expected})
    for name, run in reports.items():
        if run["expected_manifest"] != manifest:
            raise ValueError(f"{name} differs from the frozen schedule")
        if not _positive(run["timestamp_epoch"]) or run["timestamp_epoch"] <= last_time:
            raise ValueError("calibration, trial and confirmation must be independent ordered runs")
        last_time = run["timestamp_epoch"]
        for key in ("dataset_lock_sha256", "gauntlet_manifest_sha256", "environment", "tier", "slice"):
            if run.get(key) != calibration.get(key):
                raise ValueError(f"mismatched {key}")
        if run["environment"]["chip"] != expected[0]["chip"] or not run.get("dataset_lock_sha256"):
            raise ValueError("chip or dataset mismatched")
        candidate = "baseline_flags" if name == "calibration" else "candidate_flags"
        if run["workload_flags"] != [spec["baseline_flags"], spec[candidate]]:
            raise ValueError(f"{name} settings differ from plan")
        if run["lock_telemetry"].get("finalized") is not True:
            gaps.append(f"{name} lock measurements are incomplete")
        comparisons = run.get("comparisons") or []
        if len(comparisons) != 1 or not comparisons[0].get("abba_order"):
            gaps.append(f"{name} needs one comparison with measured ABBA order")
        elif comparisons[0]["abba_order"] != planned_order:
            failures.append(f"{name} did not follow the planned ABBA order")
        observed = []
        observations = {}
        lost = set()
        for parent in run["results"]:
            if parent.get("status", "ok") != "ok" or parent.get("verdict", "PASS") != "PASS":
                failures.append(f"{name} failed result")
            if parent.get("abba_repeats", len(parent["child_records"])) != len(parent["child_records"]):
                raise ValueError("incomplete scheduled repeats")
            for leg in parent["child_records"]:
                diag = leg["diagnostics"]
                ids = diag["item_ids"]
                if fixed_order is not None and fixed_order != ids:
                    raise ValueError("case order changed across runs")
                fixed_order = ids
                checkpoint = diag.get("model_checkpoint")
                if not checkpoint:
                    gaps.append(f"{name} checkpoint was not observed")
                elif checkpoint != leg["model"]:
                    raise ValueError("observed checkpoint disagrees with the planned model")
                if "per_item_backend" in diag and "ocr_backend" not in changed:
                    backends = diag["per_item_backend"]
                    if len(backends) != len(ids) or not all(backends):
                        gaps.append(f"{name} missing per-case backend")
                    elif fixed_backends and fixed_backends != dict(zip(ids, backends)):
                        raise ValueError("case backend changed")
                    else:
                        fixed_backends = dict(zip(ids, backends))
                side = int(leg["arm"] == "candidate" and name != "calibration")
                observed_config = _observed_change(leg, changed, options[side])
                if observed_config is None:
                    gaps.append(f"{name} applied settings unverified")
                observations[(leg["arm"], leg["cycle"], leg["repeat"])] = observed_config
                width = leg["diagnostics"].get("batch_size")
                if width is not None:
                    if fixed_width is not None and width != fixed_width:
                        raise ValueError("batch size changed between runs")
                    fixed_width = width
                if leg["arm"] != parent["arm"] or len(ids) != leg["n_items"] or set(ids) != cases:
                    raise ValueError("arm or input set changed between repeats")
                for case, score in zip(ids, leg["per_item_effective_scores"], strict=True):
                    if name == "calibration" and score == 1:
                        calibrated_passes.add(case)
                    elif name != "calibration" and case in calibrated_passes and score != 1:
                        lost.add(case)
                observed.extend({**leg, "case": item} for item in ids)
        failures.extend(f"{name} lost calibrated case {case!r}" for case in sorted(lost))
        failures.extend(coverage_errors(expected, observed))
        for (arm, cycle, repeat), applied in observations.items():
            if arm != "candidate" or applied is None:
                continue
            base = observations.get(("baseline", cycle, repeat))
            if base is not None and (base == applied) != (name == "calibration"):
                gaps.append(f"{name} options did not produce the planned difference")
        out = output[name] = assess_slice(run, calibration=name == "calibration")
        # A generic throughput floor can be stricter than the frozen calibration
        # or control floor. Keep its result, but use the measured interval above
        # if the saved comparison verifies that only the timing gate failed.
        timing_reasons = None
        for comparison in comparisons:
            quality = comparison.get("quality_status")
            if (
                comparison.get("gate2_memory_pass") is False or quality == "FAIL"
                or (comparison.get("gate1_quality_pass") is False and quality != "UNRESOLVED")
            ):
                failures.append(f"{name} failed aggregate quality or memory check")
            reasons = comparison.get("reasons")
            if (
                len(comparisons) == 1 and comparison.get("verdict") == "FAIL"
                and comparison.get("gate1_quality_pass") is True
                and comparison.get("gate2_memory_pass") is True
                and comparison.get("gate3_eot_pass") is False
                and quality == "PASS"
                and reasons and all(str(r).startswith("Gate3(EOT)") for r in reasons)
            ):
                timing_reasons = out["benchmark_timing_reasons"] = reasons
        aggregates = [(p.get("gate_verdict"), p.get("gate_reasons")) for p in run["results"]]
        aggregates += [(c.get("verdict"), c.get("reasons")) for c in comparisons]
        for verdict, reasons in aggregates:
            if verdict == "PASS" or (verdict == "FAIL" and timing_reasons and reasons == timing_reasons):
                continue
            if verdict == "UNRESOLVED" or (
                verdict == "FAIL" and reasons and all(str(r).startswith("Gate3(EOT)") for r in reasons)
            ):
                if out["verdict"] == "PASS":
                    out["unresolved"].append("aggregate comparison did not pass")
                    out["verdict"] = "UNRESOLVED"
            elif verdict in ("FAIL", "BLOCKED"):
                failures.append(f"{name} failed aggregate comparison")
            else:
                gaps.append(f"{name} aggregate verdict missing or unknown")
        if out["verdict"] == "FAIL":
            failures.append(f"{name} failed")
        if out["verdict"] == "UNVERIFIED":
            gaps.append(f"{name} missing evidence")

    if spec["lossless_drafting"]:
        if parity is None:
            gaps.append("greedy off/on evidence missing")
        else:
            if any(parity[k] != expected[0][k] for k in ID_FIELDS[:7]) or parity.get("temperature") != 0:
                raise ValueError("greedy evidence belongs to a different path or sampling policy")
            if {p["case"] for p in parity["pairs"]} != cases or len(parity["pairs"]) != len(cases):
                raise ValueError("greedy evidence needs every case exactly once")
            evidence = output["parity"] = greedy_parity(parity["pairs"], scenario=scenario)
            if evidence["verdict"] == "FAIL":
                failures.append("greedy tokens differ")
    if scenario in REQUIRED_BASELINES:
        if deterministic is None:
            gaps.append(f"missing {REQUIRED_BASELINES[scenario]} comparison")
        else:
            reference = deterministic["expected_manifest"]
            validate_manifest(reference)
            required = [x for x in reference["expected"] if x["arm"] == "baseline"]
            if (
                any(x["route"] != REQUIRED_BASELINES[scenario] for x in required)
                or {x["case"] for x in required} != cases
                or any(x[k] != expected[0][k] for x in required for k in ("scenario", "subtask", "chip"))
            ):
                raise ValueError("deterministic comparison does not cover the same task")
            observations = deterministic["observed"]
            failures.extend(coverage_errors(reference["expected"], observations))
            if deterministic.get("dataset_lock_sha256") != trial["dataset_lock_sha256"]:
                raise ValueError("deterministic comparison uses a different dataset")
            # Require actual results, not a directory of IDs marked PASS.
            for r in observations:
                score, valid = r.get("score"), r.get("valid")
                if (
                    not isinstance(valid, bool)
                    or type(score) not in (int, float)
                    or not 0 <= score <= 1
                    or (not valid and score != 0)
                    or not _positive(r.get("wall_sec"))
                ):
                    raise ValueError("deterministic comparison needs scored, timed observations")
                if not valid or (r["arm"] == "baseline" and score != 1):
                    failures.append("invalid or unsuccessful deterministic control")
                if r["arm"] == "candidate" and any(r[k] != expected[0][k] for k in ID_FIELDS[:7]):
                    raise ValueError("deterministic comparison uses a different candidate")
            for arm in ("baseline", "candidate"):
                records = [r for r in observations if r["arm"] == arm]
                if not records:
                    raise ValueError("missing deterministic comparison arm")
                output.setdefault("deterministic", {})[arm] = {
                    "n": len(records),
                    "valid": sum(r["valid"] for r in records),
                    "quality_per_second": sum(r["score"] for r in records) / sum(r["wall_sec"] for r in records),
                }
            good = {
                (r["case"], r["cycle"], r["repeat"])
                for r in observations
                if r["arm"] == "baseline" and r["score"] == 1
            }
            if any(
                r["arm"] == "candidate" and (r["case"], r["cycle"], r["repeat"]) in good and r["score"] != 1
                for r in observations
            ):
                failures.append("lost a passing deterministic case")
    if confirmation is not None:
        repeated = set(output["trial"]["confirm"]) & set(output["confirmation"]["confirm"])
        if repeated and all(not output[r]["unresolved"] for r in reports) and not gaps:
            failures.append("confirmed timing regression: " + ", ".join(sorted(repeated)))

    if failures:
        verdict = "FAIL"
    elif gaps:
        verdict = "UNVERIFIED"
    elif (
        any(output[r]["verdict"] != "PASS" for r in reports)
        or output.get("parity", {}).get("verdict") == "UNRESOLVED"
    ):
        verdict = "UNRESOLVED"
    else:
        verdict = "PASS"
    output["unverified"] = list(dict.fromkeys(gaps))
    output["failures"] = list(dict.fromkeys(failures))
    return {**output, "verdict": verdict}
