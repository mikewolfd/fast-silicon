"""Offline, two-finalist qualification from frozen raw benchmark records.

V1 measures throughput in effective correct items per wall second. Practical
margins apply to the observed range of paired gains, not just their mean.
Deployment checks (including actual dispatch and counter validity) belong to
the caller. A selection on fit or a tiebreak conveys no speedup claim.
"""

from collections import defaultdict
from collections.abc import Mapping
from fractions import Fraction
import hashlib
import json
import math

from .evidence import bucket_caps, validate_evidence


def qwen4_policy(slice_names, *, blind: bool, speed_tie_fraction: float, memory_tie_bytes: int,
                 bucket_percent: int = 80, min_repeats: int = 2, alpha: float = 0.05,
                 overrides: Mapping | None = None, max_throughput_loss: float = 0.10) -> dict:
    """Build the offline screening rules. Approval covers the limits only, never deployment.

    Supply the held-out split status and calibrated margins. Overrides can
    tighten max_loss, min_score and min_sources on individual capabilities.
    """
    rules = {name: {"max_loss": 0.01} for name in slice_names}
    for name, override in (overrides or {}).items():
        if name not in rules:
            raise ValueError(f"unknown capability: {name}")
        rules[name].update(override)
    return {
        "version": 1, "approved": True, "blind": blind, "profile": "offline",
        "bucket_percent": bucket_percent, "min_repeats": min_repeats, "alpha": alpha,
        "max_throughput_loss": max_throughput_loss, "speed_tie_fraction": speed_tie_fraction,
        "memory_tie_bytes": memory_tie_bytes,
        "slices": rules,
    }


def policy_hash(policy: Mapping) -> str:
    """Freeze the rules before launch. Each raw row must echo this same digest."""
    data = json.dumps(policy, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value):
    return _integer(value) or (isinstance(value, float) and math.isfinite(value))


def _fraction(value):
    return _number(value) and 0 <= value <= 1


def _policy_error(policy, manifest):
    if policy.keys() - {
        "version", "approved", "blind", "profile", "bucket_percent", "min_repeats",
        "alpha", "max_throughput_loss", "min_correct_per_sec", "speed_tie_fraction",
        "memory_tie_bytes", "slices",
    }:
        return "unknown_policy_field"
    if not _integer(policy.get("version")) or policy["version"] != 1:
        return "unsupported_policy_version"
    if policy.get("approved") is not True:
        return "policy_not_approved"
    if policy.get("profile") != "offline":
        return "unsupported_profile"
    if not _integer(policy.get("min_repeats")) or policy["min_repeats"] < 2:
        return "invalid_min_repeats"
    if manifest["repeats"] < policy["min_repeats"]:
        return "insufficient_repeats"
    if not _number(policy.get("alpha")) or not 0 < policy["alpha"] <= 0.05:
        return "invalid_alpha"
    if not _fraction(policy.get("max_throughput_loss")):
        return "invalid_max_throughput_loss"
    if not _number(policy.get("min_correct_per_sec", 0)) or policy.get("min_correct_per_sec", 0) < 0:
        return "invalid_service_floor"
    if (not _fraction(policy.get("speed_tie_fraction"))
            or not _integer(policy.get("memory_tie_bytes")) or policy["memory_tie_bytes"] < 0):
        return "invalid_tie_margins"
    slices = policy.get("slices")
    if not isinstance(slices, Mapping) or not slices:
        return "missing_slice_policy"
    if not policy["alpha"] / len(slices):
        return "invalid_alpha"
    for name, rule in slices.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(rule, Mapping)
                or rule.keys() - {"max_loss", "min_score", "min_sources"}
                or not _fraction(rule.get("max_loss")) or not _fraction(rule.get("min_score", 0))
                or not _integer(rule.get("min_sources", 1)) or rule.get("min_sources", 1) < 1):
            return "invalid_slice_policy"
    # Version 1 has one set of ceilings regardless of package labels.
    if policy["max_throughput_loss"] > 0.10 or any(rule["max_loss"] > 0.01 for rule in slices.values()):
        return "exceeds_qwen4_limits"
    return None


def _loss_upper(mean: float, n: float, alpha: float) -> float:
    """Invert the one-sided Chernoff bound for independent source losses in [0,1].

    For a proposed population mean p above the observation q, the lower tail
    is at most exp(-n * KL(q || p)). At zero this gives the exact zero-event
    binary bound for equal-size groups. With unequal group sizes, n is
    1 / largest item share. Convexity bounds each source's log moment
    generating function by its share of the largest group's bound, then
    concavity in the source mean gives the item-weighted Chernoff bound.
    """
    if mean == 0:
        return -math.expm1(math.log(alpha) / n)
    if mean >= 1:
        return 1.0
    lo, hi = mean, 1.0
    threshold = -math.log(alpha) / n
    for _ in range(54):
        p = (lo + hi) / 2
        if p == hi or p == lo:
            break
        divergence = mean * math.log(mean / p) + (1 - mean) * math.log((1 - mean) / (1 - p))
        if divergence < threshold:
            lo = p
        else:
            hi = p
    return hi


def _index(manifest, records):
    """Match rows to the exact suite including explicitly differing arm backends."""
    keys = ("package", "suite_id", "slice_hash", "guidance")
    lookup = {}
    observed = set()
    for suite in manifest["suites"]:
        slices = suite.get("slice_ids")
        if (not isinstance(slices, list) or len(slices) != len(suite["item_ids"])
                or any(not isinstance(name, str) for name in slices)):
            return None, "invalid_manifest_slice_ids"
        observed.update(slices)
        for arm in manifest["arms"]:
            backend = suite.get("backend_by_arm", {}).get(arm, suite.get("backend"))
            lookup[arm, backend, *(suite[k] for k in keys)] = suite
    if observed != manifest["policy"]["slices"].keys():
        return None, "unmatched_slice_policy"

    rows = defaultdict(list)
    for row in sorted(records, key=lambda r: (r["config_label"], r["repeat"], r["backend"], *(r[k] for k in keys))):
        arm = row["config_label"]
        suite = lookup[arm, row["backend"], *(row[k] for k in keys)]
        diag = row.get("diagnostics")
        if not isinstance(diag, Mapping) or diag.get("slice_ids") != suite["slice_ids"]:
            return None, "mismatched_slice_ids"
        rows[arm, row["repeat"]].append(row)
    return rows, None


def _critical_checks(diag, arm, failures, missing, exclusions):
    counts = diag.get("critical_substitutions")
    names = set(diag["slice_ids"])
    if _integer(counts) and counts > 0 and len(names) > 1:
        exclusions[arm].add("critical_substitutions:unattributed")
        for name in names:
            missing[name].add("unattributed_critical_substitutions")
        return
    if not isinstance(counts, Mapping):
        counts = dict.fromkeys(names, counts)
    if counts.keys() - names:
        for name in names:
            missing[name].add("unexpected_critical_substitutions")
    for name in names:
        count = counts.get(name)
        if not _integer(count) or count < 0:
            missing[name].add("invalid_critical_substitutions")
        elif count:
            failures[name][arm].add("critical_substitutions")


def _assess(manifest, rows, arms, exclusions, pending):
    """Collapse timing repeats only after checking every paired slice and service floor."""
    policy = manifest["policy"]
    rules = policy["slices"]
    source_losses = defaultdict(dict)
    source_sizes = defaultdict(dict)
    failures = {name: {arm: set() for arm in arms} for name in rules}
    missing = defaultdict(set)
    scores = {name: {arm: [] for arm in arms} for name in rules}
    rates = {arm: [] for arm in arms}
    peaks = {arm: [] for arm in arms}
    base, candidate = arms
    for repeat in range(1, manifest["repeats"] + 1):
        grouped = defaultdict(lambda: defaultdict(lambda: {arm: [] for arm in arms}))
        for arm in arms:
            runs = rows[arm, repeat]
            peaks[arm].append(max(row["peak_bytes"] for row in runs))
            credit = Fraction(0)
            for row in runs:
                _critical_checks(row["diagnostics"], arm, failures, missing, exclusions)
                for name, source, score in zip(row["diagnostics"]["slice_ids"], row["source_ids"],
                                                row["per_item_effective_scores"], strict=True):
                    value = Fraction(str(score))
                    grouped[name][source][arm].append(value)
                    credit += value
            elapsed = sum(Fraction(str(row["wall_sec"])) for row in runs)
            rate = credit / elapsed
            rates[arm].append(rate)
            if rate <= 0 or rate < Fraction(str(policy.get("min_correct_per_sec", 0))):
                exclusions[arm].add("below_service_floor")
        if rates[candidate][-1] < rates[base][-1] * (1 - Fraction(str(policy["max_throughput_loss"]))):
            exclusions[candidate].add("excessive_throughput_loss")

        for name, sources in grouped.items():
            totals = dict.fromkeys(arms, Fraction(0))
            count = 0
            for source, values in sources.items():
                n = len(values[base])
                count += n
                source_sizes[name][source] = n
                for arm in arms:
                    totals[arm] += sum(values[arm])
                # Related prompts form one independent unit. Use the worst
                # repeat, without allowing improvements to mask other losses.
                loss = (sum(values[base]) - sum(values[candidate])) / n
                losses = source_losses[name]
                losses[source] = max(losses.get(source, 0), loss)
            rule = rules[name]
            for arm, total in totals.items():
                scores[name][arm].append(float(total / count))
                if total < count * Fraction(str(rule.get("min_score", 0))):
                    failures[name][arm].add("below_floor")
            if totals[base] - totals[candidate] > count * Fraction(str(rule["max_loss"])):
                failures[name][candidate].add("excessive_loss")

    quality = {}
    alpha = policy["alpha"] / len(rules)  # Bonferroni across the frozen capabilities.
    for name, rule in rules.items():
        losses = source_losses[name]
        n = len(losses)
        sizes = source_sizes[name]
        items = sum(sizes.values())
        effective_n = items / max(sizes.values())
        mean = math.fsum(losses[source] * size for source, size in sizes.items()) / items
        bound = _loss_upper(mean, effective_n, alpha)
        unresolved = missing[name]
        if n <= 50 or n < rule.get("min_sources", 1):
            unresolved.add("insufficient_sources")
        if bound > rule["max_loss"] and not failures[name][candidate]:
            unresolved.add("uncertain_loss")
        pending.update(f"{reason}:{name}" for reason in unresolved)
        failed = set()
        for arm, reasons in failures[name].items():
            exclusions[arm].update(f"{reason}:{name}" for reason in reasons)
            failed.update(f"{arm}:{reason}" for reason in reasons)
        quality[name] = {
            "status": "FAIL" if failed else "UNRESOLVED" if unresolved else "PASS",
            "reasons": sorted(failed | unresolved), "scores": scores[name], "sources": n,
            "effective_sources": effective_n, "loss_upper": bound, "max_loss": rule["max_loss"], "alpha": alpha,
        }
    return quality, rates, peaks


def _compare(values, arms, margin, *, speed):
    base, candidate = arms
    if speed and min(values[base]) <= 0:
        return {"result": "uncertain", "reason": "zero_baseline_throughput"}
    gains = [b / a - 1 if speed else a - b for a, b in zip(values[base], values[candidate])]
    low, high = min(gains), max(gains)
    if speed:
        try:
            if not math.isfinite(high) or any(
                    not math.isfinite(v) or (v > 0 and float(v) == 0) for series in values.values() for v in series):
                return {"result": "uncertain", "reason": "invalid_derived_throughput"}
        except OverflowError:
            return {"result": "uncertain", "reason": "invalid_derived_throughput"}
    if low > margin:
        result = "candidate"
    elif high < -margin:
        result = "baseline"
    elif -margin <= low <= high <= margin:
        result = "tie"
    else:
        result = "uncertain"
    number = float if speed else int
    return {"result": result, "values": {arm: list(map(number, series)) for arm, series in values.items()},
            "paired_gain_range": [number(low), number(high)], "tie_margin": number(margin)}


def _decision(bucket, cap, objective, report, exclusions):
    excluded = {}
    eligible = []
    for arm, fit in report["fits"].items():
        reasons = set(exclusions[arm])
        if bucket in fit["over_budget_buckets_gb"]:
            reasons.add("over_budget")
        if reasons:
            excluded[arm] = sorted(reasons)
        elif report["status"] == "PASS":
            eligible.append(arm)
    decision = {"workload_hash": report["workload_hash"], "bucket_gb": bucket,
                "cap_bytes": cap, "optimization": objective,
                "eligible": eligible, "excluded": excluded, "winner": None,
                "status": report["status"], "reasons": report["reasons"]}
    if report["status"] != "PASS":
        return decision
    if not eligible:
        return {**decision, "status": "UNRESOLVED", "reasons": ["no_eligible_candidate"]}
    if len(eligible) == 1:
        return {**decision, "winner": eligible[0], "basis": "sole_eligible"}
    for metric in (objective, "memory" if objective == "speed" else "speed"):
        result = report["comparisons"][metric]["result"]
        if result == "uncertain":
            return {**decision, "status": "UNRESOLVED", "reasons": [f"uncertain_{metric}"]}
        if result != "tie":
            return {**decision, "winner": report[result], "basis": metric}
    return {**decision, "winner": report["baseline"], "basis": "retained_incumbent"}


def rank_pair(manifest, records, *, lock_swap_delta_mib) -> dict:
    """Return fit separately from the ten scoped decisions. Inspect each decision's status."""
    evidence = validate_evidence(manifest, records, lock_swap_delta_mib=lock_swap_delta_mib)
    manifest = manifest if isinstance(manifest, Mapping) else {}
    policy = manifest.get("policy")
    policy = policy if isinstance(policy, Mapping) else {}
    arms = manifest.get("arms")
    arms = sorted(arms) if isinstance(arms, Mapping) and all(isinstance(k, str) for k in arms) else []
    status = evidence["status"]
    pending = set(evidence["reasons"])
    exclusions = {arm: set() for arm in arms}
    try:
        caps = bucket_caps(policy.get("bucket_percent"))
    except ValueError:
        caps = dict.fromkeys(bucket_caps())
        pending.add("invalid_bucket_percent" if policy else "missing_policy")
    try:
        digest = policy_hash(policy) if policy else None
    except (TypeError, ValueError):
        pending.add("invalid_policy")
        digest = None
    # A missing rival cannot win a comparison, but it does not erase the
    # other arm's independently complete peak record. All other validator
    # findings preclude confirming a fit.
    peak_coverage = set(evidence["reasons"]) <= {"missing_record", "invalid_peak_bytes"}
    if digest and isinstance(records, (list, tuple)) and all(isinstance(row, Mapping) for row in records):
        if not manifest.get("policy_hash") or any(not row.get("policy_hash") for row in records):
            pending.add("missing_policy_hash")
        elif manifest["policy_hash"] != digest or any(row["policy_hash"] != digest for row in records):
            pending.add("policy_drift")
    if pending.intersection({"missing_policy_hash", "policy_drift", "invalid_policy"}):
        caps = dict.fromkeys(caps)
    fits = {}
    for arm in arms:
        peak = evidence["peak_bytes_by_arm"].get(arm)
        misses = [gb for gb, cap in caps.items() if cap is not None and peak and peak > cap]
        complete = peak_coverage and digest and caps[8] is not None and not pending - {
            "missing_record", "invalid_peak_bytes",
        }
        if complete and status != "PASS":
            complete = sum(1 for row in records if row["config_label"] == arm
                           and _integer(row.get("peak_bytes")) and row["peak_bytes"] > 0
                           ) == evidence["expected_records"] // 2
        fitting = [gb for gb in caps if gb not in misses] if complete else None
        minimum = fitting[0] if fitting else ("NONE" if len(misses) == len(caps) else "UNKNOWN")
        fits[arm] = {"config_hash": manifest["arms"][arm], "peak_bytes": peak, "fitting_buckets_gb": fitting,
                     "minimum_bucket_gb": minimum, "over_budget_buckets_gb": misses}
    report = {"version": 1, "policy_hash": digest, "evidence": evidence, "fits": fits,
              "arms": {arm: manifest["arms"][arm] for arm in arms},
              "workload_hash": manifest.get("workload_hash"), "deployment_approved": False,
              "quality": {}, "comparisons": {}}
    if not pending:
        error = _policy_error(policy, manifest)
        if not error:
            rows, error = _index(manifest, records)
        if error:
            pending.add(error)
        else:
            if policy.get("blind") is not True:
                pending.add("screening_only")
            base = manifest["baseline"]
            candidate = next(arm for arm in arms if arm != base)
            pair = (base, candidate)
            report.update(baseline=base, candidate=candidate)
            quality, rates, peaks = _assess(manifest, rows, pair, exclusions, pending)
            report["quality"] = quality
            report["comparisons"] = {
                "speed": _compare(rates, pair, Fraction(str(policy["speed_tie_fraction"])), speed=True),
                "memory": _compare(peaks, pair, policy["memory_tie_bytes"], speed=False),
            }
            if "reason" in report["comparisons"]["speed"]:
                pending.add(report["comparisons"]["speed"]["reason"])
            if exclusions[base]:
                status = "FAIL"
                pending.add("baseline_failed")
    if pending and status == "PASS":
        status = "UNRESOLVED"
    report.update(status=status, reasons=sorted(pending))
    report["decisions"] = [
        _decision(gb, cap, objective, report, exclusions)
        for gb, cap in caps.items() for objective in ("speed", "memory")
    ]
    if status == "PASS" and not any(d["winner"] for d in report["decisions"]):
        report["status"] = "UNRESOLVED"
        report["reasons"] = sorted({reason for d in report["decisions"] for reason in d["reasons"]})
    return report
