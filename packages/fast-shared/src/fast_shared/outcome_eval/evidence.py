"""Strict, opt-in checks on raw benchmark rows before aggregation or promotion.

Each A-B-B-A round has two paired repeats, except a possible last A-B pair. The caller retains the original rows and
provides whole-job peaks in bytes and the final lock-window swap measurement.
PASS establishes evidence completeness and screening floors, not a speed claim.
"""

from collections.abc import Mapping, Sequence
from decimal import Decimal
import math

_IDENTITY = ("package", "suite_id", "slice_hash", "guidance")


def _integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value) -> bool:
    return _integer(value) and value > 0


def _finite(value) -> bool:
    return _integer(value) or (isinstance(value, float) and math.isfinite(value))


def _score(value) -> bool:
    return _finite(value) and 0 <= value <= 1


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def bucket_caps(percent: int = 80) -> dict[int, int]:
    """Return integer byte ceilings for decimal GB labels under a fixed policy."""
    if not _positive_int(percent) or percent > 80:
        raise ValueError("percent must be an integer from 1 through 80")
    return {gb: gb * 1_000_000_000 * percent // 100 for gb in (8, 16, 24, 36, 48)}


def fitting_buckets(peak_bytes: int, percent: int = 80) -> list[int]:
    """An empty list means a measured miss. Unknown peaks cannot decide fit."""
    if not _positive_int(peak_bytes):
        raise ValueError("peak_bytes must be a positive integer")
    return [gb for gb, cap in bucket_caps(percent).items() if peak_bytes <= cap]


class _Findings:
    def __init__(self):
        self.failed = set()
        self.blocked = set()
        self.unresolved = set()

    def result(self) -> dict:
        status = "PASS"
        if self.failed:
            status = "FAIL"
        elif self.blocked:
            status = "BLOCKED"
        elif self.unresolved:
            status = "UNRESOLVED"
        return {"status": status, "reasons": sorted(self.failed | self.blocked | self.unresolved)}

    def swap(self, delta, window):
        if not _finite(delta):
            self.unresolved.add(f"invalid_{window}_swap")
        elif delta > 0:
            self.failed.add(f"positive_{window}_swap")


def _index_manifest(manifest, findings):
    """Index both backend identities to the same suite for explicit cross-backend pairs."""
    if not isinstance(manifest, Mapping):
        findings.unresolved.add("missing_manifest")
        return {}
    if not _integer(manifest.get("version")) or manifest.get("version") != 1:
        findings.unresolved.add("unsupported_manifest_version")
    if manifest.get("smoke") or manifest.get("advisory_gates"):
        findings.blocked.add("diagnostic_only")
    if not _text(manifest.get("workload_hash")):
        findings.unresolved.add("missing_workload_hash")
    for field in ("capacity_bytes", "limit_bytes", "repeats"):
        if not _positive_int(manifest.get(field)):
            findings.unresolved.add(f"invalid_{field}")
    if "rounds" in manifest and _positive_int(manifest.get("repeats")):
        if not _positive_int(manifest["rounds"]) or manifest["rounds"] != (manifest["repeats"] + 1) // 2:
            findings.failed.add("inconsistent_round_count")
    arms = manifest.get("arms")
    if (not isinstance(arms, Mapping) or len(arms) != 2
            or not all(_text(label) and _text(value) for label, value in arms.items())
            or not _text(manifest.get("baseline")) or manifest["baseline"] not in arms):
        findings.unresolved.add("invalid_arms")
        return {}
    suites = manifest.get("suites")
    if not isinstance(suites, list) or not suites:
        findings.unresolved.add("missing_suites")
        return {}

    index = {}
    for i, suite in enumerate(suites):
        if not isinstance(suite, Mapping) or not all(_text(suite.get(k)) for k in _IDENTITY):
            findings.unresolved.add("invalid_suite_identity")
            continue
        if not all(_score(suite.get(k)) for k in ("min_score", "max_loss")):
            findings.unresolved.add("invalid_quality_policy")
        items, sources = suite.get("item_ids"), suite.get("source_ids")
        if (not isinstance(items, list) or not items or not all(map(_text, items))
                or len(set(items)) != len(items) or not isinstance(sources, list)
                or len(sources) != len(items) or not all(map(_text, sources))):
            findings.unresolved.add("invalid_ordered_ids")
        backends = suite.get("backend_by_arm", dict.fromkeys(arms, suite.get("backend")))
        if (not isinstance(backends, Mapping) or backends.keys() != arms.keys()
                or not all(map(_text, backends.values()))):
            findings.unresolved.add("invalid_backend")
            continue
        for label, backend in backends.items():
            key = (label, backend, *(suite[k] for k in _IDENTITY))
            if key in index:
                findings.failed.add("duplicate_suite")
            index[key] = i
    return index


def validate_manifest(manifest: Mapping) -> dict:
    """Check the frozen workload before launching either arm."""
    findings = _Findings()
    _index_manifest(manifest, findings)
    return findings.result()


def _check_execution(row, findings):
    status, process = row.get("status"), row.get("process_status")
    verdict, rc = row.get("gate_verdict"), row.get("returncode")
    diagnostics = row.get("diagnostics")
    for field in ("device_guard_tripped", "memory_guard_tripped"):
        if row.get(field) or (isinstance(diagnostics, Mapping) and diagnostics.get(field)):
            findings.failed.add(field)
    if status == "timeout" or process == "timeout":
        findings.failed.add("timeout")
    if verdict == "FAIL":
        findings.failed.add("gate_failed")
    if status in ("failed", "error", "cancelled") or process in ("failed", "error", "cancelled"):
        findings.failed.add("process_failed")
    if status == "skipped" or process == "skipped" or verdict == "SKIP" or rc == 3:
        if (status, process, verdict, rc) == ("skipped", "skipped", "SKIP", 3) and _integer(rc):
            findings.blocked.add("required_skip")
        else:
            findings.failed.add("inconsistent_skip")
        return
    if not _integer(rc):
        findings.unresolved.add("missing_returncode")
    elif rc != 0:
        findings.failed.add("nonzero_exit")
    if status == "blocked" or process == "blocked" or verdict == "BLOCKED":
        findings.blocked.add("required_check_blocked")
    elif (status, process, verdict) != ("ok", "ok", "PASS"):
        findings.unresolved.add("execution_not_verified")


def _check_scores(row, suite, findings):
    for field in ("item_ids", "source_ids"):
        if row.get(field) is None:
            findings.unresolved.add(f"missing_{field}")
        elif row[field] != suite[field]:
            findings.failed.add(f"mismatched_{field}")
    count = len(suite["item_ids"])
    if not _positive_int(row.get("n_items")) or row["n_items"] != count:
        findings.unresolved.add("invalid_item_count")
    items, score = row.get("per_item_effective_scores"), row.get("objective_score_e2e")
    if not _score(score):
        findings.unresolved.add("invalid_objective_score")
        return None
    if score < suite["min_score"]:
        findings.failed.add("below_score_floor")
    if not isinstance(items, list) or len(items) != count or not all(map(_score, items)):
        findings.unresolved.add("invalid_item_scores")
    # The existing outcome writer rounds both the mean and the items independently.
    elif not math.isclose(math.fsum(items) / count, score, abs_tol=2e-6):
        findings.failed.add("inconsistent_score")
    return score


def validate_evidence(
    manifest: Mapping, records: Sequence[Mapping], *, lock_swap_delta_mib: float | None
) -> dict:
    """Check all expected keys and every raw outcome, including unattributed failures.

    Peak fields retain the worst observed values even on failure. Only PASS
    establishes complete peak coverage. A supplied limit can tighten the host
    guard but cannot raise it above 80% of actual byte capacity.
    """
    findings = _Findings()
    index = _index_manifest(manifest, findings)
    ready = bool(index) and not findings.failed and not findings.unresolved
    # Retain proven overruns even when other evidence is missing.
    limits = []
    if isinstance(manifest, Mapping):
        if _positive_int(manifest.get("capacity_bytes")):
            limits.append(manifest["capacity_bytes"] * 80 // 100)
        if _positive_int(manifest.get("limit_bytes")):
            limits.append(manifest["limit_bytes"])
    limit = min(limits, default=None)
    expected = len(index) * manifest["repeats"] if ready else None
    findings.swap(lock_swap_delta_mib, "lock")
    seen, pairs, peaks = set(), {}, {}
    peak = None
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        findings.unresolved.add("invalid_records")
        records = ()
    for row in records:
        if not isinstance(row, Mapping):
            findings.unresolved.add("invalid_record")
            continue
        _check_execution(row, findings)
        findings.swap(row.get("swap_delta_mib"), "arm")
        wall = row.get("wall_sec")
        if not _finite(wall) or wall <= 0:
            findings.unresolved.add("invalid_wall_sec")
        value = row.get("peak_bytes")
        if not _positive_int(value):
            findings.unresolved.add("invalid_peak_bytes")
        else:
            peak = max(peak or 0, value)
            if limit is not None and value > limit:
                findings.failed.add("peak_exceeds_limit")
        if not ready:
            continue
        label, repeat = row.get("config_label"), row.get("repeat")
        key = (label, row.get("backend"), *(row.get(k) for k in _IDENTITY))
        if not all(map(_text, key)) or not _positive_int(repeat):
            findings.unresolved.add("missing_record_identity")
            continue
        if row.get("round") is None:
            findings.unresolved.add("missing_round")
        elif not _positive_int(row["round"]) or row["round"] != (repeat + 1) // 2:
            findings.failed.add("inconsistent_round")
        if key not in index or repeat > manifest["repeats"]:
            findings.failed.add("unexpected_record")
            continue
        if row.get("workload_hash") != manifest["workload_hash"] or row.get("config_hash") != manifest["arms"][label]:
            findings.failed.add("manifest_drift")
        suite_id = index[key]
        if (suite_id, repeat, label) in seen:
            findings.failed.add("duplicate_record")
        seen.add((suite_id, repeat, label))
        if _positive_int(value):
            peaks[label] = max(peaks.get(label, 0), value)
        score = _check_scores(row, manifest["suites"][suite_id], findings)
        if score is not None:
            pairs.setdefault((suite_id, repeat), {})[label] = score

    # Every observed key belongs to the plan, so cardinality proves coverage
    # without allocating a potentially large cross product from untrusted JSON.
    if ready:
        if len(seen) != expected:
            findings.unresolved.add("missing_record")
        baseline = manifest["baseline"]
        candidate = next(label for label in manifest["arms"] if label != baseline)
        for (suite_id, _), scores in pairs.items():
            if len(scores) == 2:
                tolerance = manifest["suites"][suite_id]["max_loss"]
                if Decimal(str(scores[baseline])) - Decimal(str(scores[candidate])) > Decimal(str(tolerance)):
                    findings.failed.add("excessive_paired_loss")
    return {
        **findings.result(),
        "peak_bytes": peak,
        "peak_bytes_by_arm": peaks,
        "effective_limit_bytes": limit,
        "expected_records": expected,
        "matched_records": len(seen),
    }
