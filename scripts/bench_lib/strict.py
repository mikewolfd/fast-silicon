"""Opt-in ABBA qualification. Persist launch intent separately from worker observations."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shlex
from typing import Mapping

from . import pressure
from .observations import _integer, fingerprint

REPO_ROOT = Path(__file__).resolve().parents[2]


def worker_model(path):
    return (REPO_ROOT / Path(path).expanduser()).resolve()


def pack_identity(codec, directory, *, verify=False):
    """Freeze generated pack hashes and detect replacements without hashing inside timed runs."""
    root = worker_model(directory)
    path = root / f"{codec}_manifest.json"
    body = json.loads(path.read_text())
    receipt = json.loads((root.parent / "receipt.json").read_text())
    if not body.get("layer_files"):
        raise ValueError("missing layer files")
    files = {}
    for key, rel in body["layer_files"].items():
        item = (root / rel).resolve()
        if not item.is_relative_to(root) or item.suffix != ".safetensors":
            raise ValueError("pack contains a nonlocal layer")
        info = item.stat()
        digest = receipt["sha256"][rel]
        if verify:
            from fast_shared.runtime_lessons import nocache_open

            with nocache_open(item) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"{codec} pack checksum failed at layer {key}")
        files[key] = (rel, digest, info.st_size, info.st_mtime_ns, info.st_ino)
    return fingerprint([body, files, receipt["revision"]])


def check_qwen4_slots(capacity_bytes: int, requested: int | None) -> None:
    """Reject impossible widths before loading. The exact weight size is not known yet."""
    from fast_qwen4._slots import maximum_slots

    ceiling = maximum_slots(capacity_bytes / 2**30, compact=True)
    if requested is not None and requested > ceiling:
        raise ValueError(f"Qwen4 B={requested} exceeds the engine maximum of {ceiling} on this host")


def model_identity(directory):
    """Bind canonical location and local file versions. Does not rehash multi-GB tensors."""
    root = worker_model(directory)
    files = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix in {".json", ".safetensors", ".model", ".py"}:
            stat = path.stat()
            files.append([path.name, path.resolve().name, stat.st_size, stat.st_mtime_ns])
    return {"checkpoint_config_sha256": hashlib.sha256((root / "config.json").read_bytes()).hexdigest(),
            "snapshot_fingerprint": fingerprint([str(root), files])}


CODEC_DIRS = ("l5_dir", "e8_dir", "xort_dir")
SPECIAL = ("mtp", "gdn", "cot")
GATE = "qwen4-hw-gate"
GATE_PAIRS = 4


def codec_flags(parser: argparse.ArgumentParser) -> None:
    for name in CODEC_DIRS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, help="fast-qwen4 weight directory")


def options(parser: argparse.ArgumentParser, *, live: bool = True) -> None:
    parser.add_argument("--qualify", action="store_true", help="Require complete paired evidence (no speed claim)")
    parser.add_argument("--qualification-manifest", type=Path, help="Frozen version 1 evidence manifest")
    if live:
        codec_flags(parser)
        parser.add_argument("--arm-override", action="append", default=[], metavar="NAME",
                            help="Allow a named shared flag to vary by arm, e.g. batch-size")


def validate_mode(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """A frozen comparison must never fall back to the ordinary benchmark."""
    if args.qualify and getattr(args, "expected_manifest", None) is not None:
        parser.error("use separate comparison modes for workload and codec qualification")
    if not args.qualify and (args.qualification_manifest is not None or getattr(args, "arm_override", None)):
        parser.error("--qualification-manifest and --arm-override require --qualify")


def shared_flags(args: argparse.Namespace) -> str:
    dirs = [f"--{name.replace('_', '-')}={getattr(args, name)}"
            for name in CODEC_DIRS if getattr(args, name, None) is not None]
    return " ".join(filter(None, (args.extra_args, shlex.join(dirs))))


def config_values(extra: argparse.Namespace) -> dict:
    # Suite selection varies across child processes of the same arm.
    selectors = {"qwen4_suite", "qwen4_manifest", "categories", "include_long_context", "include_tier2_gauntlet"}
    return {k: v for k, v in vars(extra).items() if k not in selectors and not k.startswith("_")}


def config_hash(extra: argparse.Namespace) -> str:
    return fingerprint(config_values(extra))


def workload_hash(args: argparse.Namespace, lock_sha: str, gauntlet_sha: str | None) -> str:
    return fingerprint({"tier": args.tier, "slice": args.slice, "max_items": args.max_items,
                        "dataset_lock": lock_sha, "gauntlet": gauntlet_sha})


def observe(row: dict, extra: argparse.Namespace, workload: str) -> None:
    """Called inside the worker. No expected values are available here."""
    diag = row.get("diagnostics") or {}
    if diag.get("arm_label"):
        row["display_label"] = row.get("config_label")
        row["config_label"] = diag["arm_label"]
    for key in ("item_ids", "source_ids", "suite_id", "backend", "guidance", "peak_bytes", "swap_delta_mib"):
        if key in diag:
            row[key] = diag[key]
    if "item_ids" in row and "source_ids" in row:
        row["slice_hash"] = fingerprint([row["item_ids"], row["source_ids"]])
    row.update(config_hash=config_hash(extra), workload_hash=workload)
    row["worker_config"] = json.loads(json.dumps(config_values(extra), default=str))


def manifest_for(args: argparse.Namespace) -> dict:
    from fast_shared.outcome_eval.evidence import validate_manifest

    if not args.qualification_manifest:
        raise ValueError("missing --qualification-manifest")
    manifest = json.loads(args.qualification_manifest.read_text(encoding="utf-8"))
    verdict = validate_manifest(manifest)
    if verdict["status"] != "PASS":
        raise ValueError(f"invalid qualification manifest {verdict['reasons']}")
    if "policy" in manifest and manifest.get("policy_hash") != fingerprint(manifest["policy"]):
        raise ValueError("missing or changed policy hash")
    checks = manifest.get("required_checks", {})
    if not isinstance(checks, dict) or any(
        not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k for k in keys)
        for keys in checks.values()
    ):
        raise ValueError("required_checks must map extra suite names to nonempty lists of acceptance keys")
    excluded = manifest.get("excluded_suites", [])
    if excluded not in ([], ["mtp"]) or any(s["suite_id"] in excluded for s in manifest["suites"]):
        raise ValueError("only a non-required mtp slice can be excluded")
    return manifest


def blocked(reason: str) -> int:
    print(json.dumps({"qualification": {"status": "BLOCKED", "reasons": [reason]}}))
    return 1


def _expected(manifest: dict, package: str, label: str, special: str | None) -> list[dict]:
    return [
        {"package": package, "suite_id": s["suite_id"], "slice_hash": s["slice_hash"],
         "guidance": s["guidance"], "backend": s.get("backend_by_arm", {}).get(label, s.get("backend"))}
        for s in manifest["suites"] if s["package"] == package
        and (s["suite_id"] if s["suite_id"] in SPECIAL else None) == special
    ]


class Run:
    """Checkpoint before each spawn and after its return. Interrupted reports cannot qualify."""

    def __init__(self, args: argparse.Namespace, extras: list[str], host: dict):
        if not args.json_out:
            raise ValueError("--qualify requires --json-out to save the launch record before spawning")
        if any(getattr(args, k, False) for k in ("smoke", "advisory_gates", "omit_item_scores", "no_wired_limit",
                                                "allow_contended", "dry_run", "compare", "rebuild_manifest")):
            raise ValueError("qualification requires live paired runs with all scores, guards and gates enabled")
        self.manifest = manifest_for(args)
        self.path = Path(args.json_out).expanduser()
        if self.path.resolve() == args.qualification_manifest.resolve():
            raise ValueError("qualification manifest cannot be the output path")
        if set(extras) != set(self.manifest.get("required_checks", {})):
            raise ValueError("extra suite plan differs from required_checks")
        self.launches: list[dict] = []
        self.records: list[dict] = []
        self.stopped = False
        self.gate_directory = None
        self.host = host
        if "policy" in self.manifest and host != self.manifest.get("host"):
            raise ValueError("frozen host or software differs from current host")
        if self.host["capacity_bytes"] != self.manifest["capacity_bytes"]:
            raise ValueError("declared capacity does not match the observed host")
        self.non_comparable: list[str] = []
        self.extra_suites: list[dict] = []

    def bind_gate(self, extras: Mapping[str, argparse.Namespace]) -> None:
        if GATE not in self.manifest.get("required_checks", {}):
            return
        if any(getattr(extra, key, None) for extra in extras.values() for key in CODEC_DIRS):
            raise ValueError("standalone hardware parity cannot verify weight overlays")
        paths = {worker_model(extra.model_dir) for extra in extras.values() if extra.model_dir}
        if len(paths) != 1 or not all(extra.model_dir for extra in extras.values()):
            raise ValueError("native hardware gate requires one explicit common model directory")
        directory = paths.pop()
        if any(self.manifest.get(k) != v for k, v in model_identity(directory).items()):
            raise ValueError("unverified checkpoint configuration for hardware gate")
        self.gate_directory = str(directory)

    def check_mtp(self, extras: Mapping[str, argparse.Namespace]) -> None:
        # Rung 2 materializes different cases for b1 and batch. Keep the common
        # suites, recording the exclusion before the first regular launch.
        if len({int(extra.batch_size or 1) == 1 for extra in extras.values()}) == 1:
            return
        if any(s["suite_id"] == "mtp" for s in self.manifest["suites"]) or self.manifest.get("excluded_suites"):
            self.non_comparable = ["mtp"]

    def begin_extra(self, name: str) -> None:
        self.extra_suites.append({"name": name, "status": "pending"})
        self.save()

    def end_extra(self, result: dict) -> None:
        self.extra_suites[-1] = result
        self.save()

    def save(self, payload: dict | None = None) -> None:
        data = {"qualification_manifest": self.manifest, "launches": self.launches,
                "results": self.records, "non_comparable": self.non_comparable,
                "extra_suites": self.extra_suites, **(payload or {})}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def launch(self, package: str, label: str, repeat: int, extra: argparse.Namespace) -> dict:
        special = extra.qwen4_suite if extra.qwen4_suite in SPECIAL else None
        expected = _expected(self.manifest, package, label, special)
        if not expected:
            raise ValueError(f"no expected suites for {package} {special or 'regular'}")
        item = {"config_label": label, "config_hash": config_hash(extra), "package": package,
                "round": (repeat + 1) // 2, "repeat": repeat, "special": special, "expected": expected,
                "launch_id": len(self.launches) + 1}
        if "policy" in self.manifest:
            item["policy_hash"] = fingerprint(self.manifest["policy"])
        self.launches.append(item)
        self.save()
        return item

    def finish(self, payload: dict) -> int:
        payload.update(qualification_manifest=self.manifest, launches=self.launches, observed_host=self.host,
                       non_comparable=self.non_comparable)
        verdict = check(self.manifest, payload)
        payload["qualification"] = verdict
        self.save(payload)
        print(json.dumps({"qualification": verdict}, indent=2))
        return int(verdict["status"] != "PASS")


def process_records(result: dict, launch: dict) -> list[dict]:
    """Keep the child payload and the actual exit together, including contradictory success JSON."""
    rows = (result.get("payload") or {}).get("records") if isinstance(result.get("payload"), dict) else None
    status = "timeout" if result.get("timed_out") else result.get("status")
    code = result.get("returncode")
    process = {"process_status": status, "returncode": code, "launch_id": launch["launch_id"],
               "repeat": launch["repeat"], "round": launch["round"]}
    launch.update(process)
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        tail = str(result.get("stderr_tail") or result.get("stderr") or result.get("stdout") or "")
        reason = "timeout" if status == "timeout" else "load" if "FileNotFoundError" in tail else "worker"
        launch.update(error=reason, stderr_tail=tail[-2000:], payload=result.get("payload"))
        return [{**process, "status": "failed", "gate_verdict": "FAIL", "error": reason,
                 "stderr_tail": tail[-2000:], "affected_keys": launch["expected"]}]
    return [{**r, **process} for r in rows]


def _paired_gate_measurements(receipt):
    """Check trial provenance and recompute rates before applying the hardware gate."""
    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    pairs, trials = receipt["pairs"], receipt["trials"]
    if len(pairs) != GATE_PAIRS or len(trials) != 2 * GATE_PAIRS:
        return False
    if set(receipt["pipelined"]) != {"pipelined_prose", "pipelined_5k_grounded"} or any(
        not isinstance(flag, bool) for flag in receipt["pipelined"].values()
    ):
        return False
    for i, pair in enumerate(pairs):
        first, second = trials[2 * i:2 * i + 2]
        fast, reference = (second, first) if i % 2 else (first, second)
        if (fast["engine"] != "fast" or reference["engine"] != "reference"
                or any(not _integer(item["pair"]) or item["pair"] != i + 1 for item in (pair, fast, reference))
                or not isinstance(fast["fast_b1"], bool)
                or not positive(fast["steady_gib"]["mlx_active"])
                or not positive(fast["prefill_peak_gib"]["phys_footprint"])):
            return False
        for phase in ("decode", "prefill"):
            rate = f"{phase}_tok_s"
            for trial in (fast, reference):
                count, elapsed = trial[f"{phase}_tokens"], trial[f"{phase}_seconds"]
                if (not _integer(count) or count <= 0 or not positive(elapsed)
                        or not positive(trial[rate]) or trial[rate] != count / elapsed):
                    return False
            if pair[f"{phase}_ratio"] != fast[rate] / reference[rate]:
                return False
    return True


def _check_extras(manifest: dict, doc: dict, fail: list, block: list) -> None:
    required = manifest.get("required_checks", {})
    extras = doc.get("extra_suites", [])
    if not isinstance(extras, list) or any(not isinstance(r, dict) for r in extras):
        block.append("malformed extra_suites")
        return
    if Counter(r.get("name") for r in extras) != Counter(required.keys()):
        block.append("missing, duplicate or unexpected extra suite")
    for item in extras:
        name = item.get("name")
        if (item.get("status") != "ok" or not _integer(item.get("returncode"))
                or item.get("returncode") != 0):
            fail.append(f"{name} extra process failed")
        acc = item.get("acceptance")
        keys = set(required.get(name, ()))
        if name == GATE:
            keys.update(("parity", "memory", "speed", "self_checks"))
            receipt = item.get("receipt")
            if (not isinstance(receipt, dict) or not receipt.get("parity")
                    or not receipt.get("snapshot_fingerprint")
                    or receipt.get("snapshot_fingerprint") != manifest.get("snapshot_fingerprint")
                    or not receipt.get("checkpoint_config_sha256")
                    or receipt.get("checkpoint_config_sha256") != manifest.get("checkpoint_config_sha256")
                    or receipt.get("acceptance") != acc):
                block.append("hardware gate checkpoint or parity unavailable")
            else:
                from bench_qwen4_hw_gate import evaluate_gate
                try:
                    if (set(receipt["parity"]) != {"prose", "json", "5k_grounded", "low_think_math"}
                            or not _paired_gate_measurements(receipt)
                            or evaluate_gate(receipt) != acc):
                        block.append("hardware gate does not match measured checks")
                except (AttributeError, KeyError, TypeError, ValueError):
                    block.append("incomplete hardware gate measurements")
        if not isinstance(acc, dict):
            block.append(f"{name} missing acceptance")
            continue
        for key in keys | set(acc):
            if acc.get(key) is False:
                fail.append(f"{name} failed {key}")
            elif acc.get(key) is not True:
                block.append(f"{name} missing acceptance for {key}")


def check(manifest: dict, doc: dict) -> dict:
    """Single live and replay decision on raw repeats after lock release."""
    from fast_shared.outcome_eval.evidence import validate_evidence

    fail: list[str] = []
    block: list[str] = []
    if not isinstance(doc, dict):
        raise ValueError("report must be an object")
    if doc.get("non_comparable", []) != manifest.get("excluded_suites", []):
        block.append("non-comparable required suite or undeclared exclusion")
    host = doc.get("observed_host")
    if not isinstance(host, dict) or host.get("capacity_bytes") != manifest.get("capacity_bytes"):
        block.append("missing or mismatched observed host capacity")
    if "policy" in manifest and (host != manifest.get("host") or not host):
        block.append("host or software drift")
    if "expected_manifest" in doc:
        block.append("unexpected workload manifest in codec report")
    if doc.get("qualification_manifest") != manifest:
        block.append("missing or changed qualification manifest")
    if any(doc.get(k) for k in ("smoke", "advisory_gates", "dry_run", "quiescence_warnings_start",
                                "quiescence_warnings_end")):
        block.append("smoke, advisory, dry-run or contended report")
    rows = doc.get("results", [])
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError("results must contain worker records")
    telemetry = doc.get("lock_telemetry", doc.get("lock_swap_window"))
    swap = telemetry.get("swap_delta_mib") if isinstance(telemetry, dict) else None
    if not isinstance(telemetry, dict) or telemetry.get("finalized") is not True:
        block.append("unfinalized lock")
    _, reason = pressure.assess(doc.get("pressure_window"))
    if reason:
        (fail if reason == "swap_growth" else block).append("lock " + reason)
    verdict = validate_evidence(manifest, rows, lock_swap_delta_mib=swap)
    launches = doc.get("launches", [])
    if not isinstance(launches, list) or not launches:
        block.append("missing launch records")
        launches = []
    if any(not isinstance(item, dict) or not _integer(item.get("launch_id")) for item in launches):
        raise ValueError("invalid launch descriptor")
    by_id = {item["launch_id"]: item for item in launches}
    identities = [(it.get("package"), it.get("special"), it.get("config_label"), it.get("repeat"))
                  for it in launches]
    if len(set(identities)) != len(identities):
        fail.append("duplicate launch identity")
    for position, item in enumerate(launches, 1):
        if "policy" in manifest and item.get("policy_hash") != manifest.get("policy_hash"):
            block.append("launch policy mismatch")
        if item["launch_id"] != position:
            block.append("invalid launch order")
        expected = _expected(manifest, item["package"], item["config_label"], item.get("special"))
        observed = [r for r in rows if r.get("launch_id") == item["launch_id"]]
        delta, reason = pressure.assess(item.get("pressure_window"))
        if reason:
            (fail if reason == "swap_growth" else block).append(f"launch {item['launch_id']} {reason}")
        if any(r.get("swap_delta_mib") != delta for r in observed):
            block.append("arm pressure mismatch")
        if Counter(fingerprint(s) for s in expected) != Counter(
            fingerprint({k: r.get(k) for k in ("package", "suite_id", "slice_hash", "guidance", "backend")})
            for r in observed
        ):
            block.append("incomplete suite coverage within launch")
    for package, special in {(key[0], key[1]) for key in identities}:
        base = manifest["baseline"]
        candidate = next(label for label in manifest["arms"] if label != base)
        ordered = [(label, repeat) for pkg, kind, label, repeat in identities
                   if (pkg, kind) == (package, special)]
        for i, pair in enumerate(ordered):
            n = 1 + i // 2
            if pair != (base if i % 4 in (0, 3) else candidate, n):
                block.append("incorrect ABBA order")
                break
    if len(by_id) != len(launches) or set(by_id) != {r.get("launch_id") for r in rows}:
        block.append("unattributed result or incomplete launch")
    for row in rows:
        if row.get("status") == "ok":
            if fingerprint(row.get("worker_config")) != row.get("config_hash"):
                block.append("worker configuration mismatch")
            if GATE in manifest.get("required_checks", {}) or "policy" in manifest:
                cfg = row.get("worker_config") or {}
                if (not cfg.get("model_dir") or not row.get("snapshot_fingerprint")
                        or any(row.get(k) != manifest.get(k) for k in ("snapshot_fingerprint", "checkpoint_config_sha256"))):
                    block.append("worker checkpoint mismatch")
                if GATE in manifest.get("required_checks", {}) and any(cfg.get(k) for k in CODEC_DIRS):
                    block.append("standalone hardware gate cannot verify overlay")
            if "policy" in manifest:
                from .observations import execution_issue
                issue = execution_issue(row, manifest)
                if issue:
                    block.append(issue)
        item = by_id.get(row.get("launch_id"))
        if item is None:
            if row.get("status") == "failed":
                fail.append(f"unattributed failure {row.get('error')}")
            continue
        if row.get("suite_id") in (*SPECIAL, "cat6"):
            diag = row.get("diagnostics") or {}
            matching = [s for s in manifest["suites"] if s["suite_id"] == row["suite_id"]
                        and s["package"] == row.get("package")]
            if not diag.get("manifest_sha256") or any(
                s.get("manifest_sha256") != diag["manifest_sha256"] for s in matching
            ):
                block.append("missing or changed suite manifest")
        if item.get("error"):
            fail.append(f"launch {item['launch_id']} {item['error']}")
        for key in ("package", "config_label", "config_hash", "repeat", "round", "returncode", "process_status"):
            if item.get(key) != row.get(key):
                block.append(f"launch {item['launch_id']} mismatched {key}")
        expected = _expected(manifest, item["package"], item["config_label"], item.get("special"))
        if item.get("expected") != expected or not any(all(row.get(k) == v for k, v in s.items()) for s in expected):
            block.append(f"launch {item['launch_id']} suite mismatch")
    _check_extras(manifest, doc, fail, block)
    if fail or (block and verdict["status"] != "FAIL"):
        verdict["status"] = "FAIL" if fail else "BLOCKED"
    verdict["reasons"].extend(dict.fromkeys(fail + block))
    verdict["scope"] = "offline_comparison" if "policy" in manifest else "evidence_only"
    verdict["deployment_approved"] = False
    if verdict["status"] == "PASS" and "policy" in manifest:
        from fast_shared.outcome_eval.qualification import rank_pair

        ranking = rank_pair(manifest, rows, lock_swap_delta_mib=swap)
        ranking["execution_host"] = {k: host.get(k) for k in ("chip", "macos_ver", "mlx_ver", "machine")}
        ranking["manifest_hash"] = fingerprint(manifest)
        ranking["snapshot_fingerprint"] = manifest["snapshot_fingerprint"]
        ranking["profile"] = manifest["policy"].get("profile")
        ranking["backends"] = {arm: sorted({
            event["backend"] for row in rows if row["config_label"] == arm
            for trace in row["diagnostics"]["executions"] for event in trace["dispatch"]
        }) for arm in manifest["arms"]}
        ranking["evidence_id"] = fingerprint([manifest, launches, rows, telemetry, doc["pressure_window"]])
        verdict.update(status=ranking["status"], reasons=ranking["reasons"], ranking=ranking,
                       ranking_hash=fingerprint(ranking))
    return verdict


def replay_summary(decisions):
    """Keep each report independent. Never choose a ranking by input order."""
    if len(decisions) == 1:
        return decisions[0]
    status = max((d["status"] for d in decisions), key=("PASS", "UNRESOLVED", "BLOCKED", "FAIL").index)
    reasons = {r for d in decisions for r in d.get("reasons", [])}
    outcomes = {tuple(sorted((r["bucket_gb"], r["optimization"], r["status"], r.get("winner"))
                             for r in d.get("ranking", {}).get("decisions", []))) for d in decisions}
    if status == "PASS" and len(outcomes) > 1:
        status = "UNRESOLVED"
        reasons.add("reports disagree on a bucket decision")
    return {"status": status, "reasons": sorted(reasons), "deployment_approved": False}


def replay(args: argparse.Namespace, paths: list[str]) -> int:
    """Each saved ABBA report must qualify independently, including self-comparisons."""
    try:
        if getattr(args, "advisory_gates", False) or getattr(args, "smoke", False):
            raise ValueError("smoke/advisory comparison cannot qualify")
        manifest = manifest_for(args)
        decisions = [check(manifest, json.loads(path.read_text(encoding="utf-8")))
                     for path in dict.fromkeys(Path(p).resolve() for p in paths)]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        return blocked(str(exc))
    verdict = replay_summary(decisions)
    print(json.dumps({"qualification": verdict, "reports": decisions}, indent=2))
    return int(verdict["status"] != "PASS")


def host_metadata() -> dict:
    """Use CPU-only probes before the coordinator acquires the lock."""
    from fast_shared.hw_check import host_phys_memory_bytes
    from .showcase import probe_host_metadata_no_mlx

    meta = probe_host_metadata_no_mlx()
    return {**meta, "brand": meta["chip"], "macos_version": meta["macos_ver"],
            "mlx_version": meta["mlx_ver"], "capacity_bytes": host_phys_memory_bytes(default=0)}


def check_package_flags(package: str, flags: str) -> None:
    """Reject cross-package flags even if the shared parser accepts them."""
    common = {"--model-dir", "--categories", "--batch-size", "--include-long-context",
              "--include-tier2-gauntlet", "--mmlu-max-tokens", "--no-llguidance",
              "--mlx-cache-limit-mb", "--external-structured-eval", "--qwen4-manifest"}
    supported = {
        "fast-qwen4": {"--qwen4-suite", "--ple-mmap", "--ple-path", "--vocab-profile",
                       "--mtp", "--gdn-state-mode", "--fp32-router", "--no-fp32-router",
                       "--cold-expert-offload", "--kv-mode", "--indexer-mode",
                       "--l5-dir", "--e8-dir", "--xort-dir"},
        "fast-gemma4": {"--mode", "--ane-variant", "--kv-i8", "--no-kv-i8",
                        "--gemma-json-layout", "--gemma-vocab-out", "--lm-head-mode",
                        "--mlp-dtype", "--mtp-drafter", "--mtp-drafter-path", "--l5-dir"},
        "fast-qwen3": {"--mode", "--kv-i8", "--no-kv-i8", "--kv-mode",
                       "--qwen-rolling", "--qwen-json-layout", "--l5-dir"},
    }
    if package not in supported:
        raise ValueError(f"no qualification adapter for {package}")
    keys = {tok.partition("=")[0] for tok in shlex.split(flags) if tok.startswith("--")}
    unknown = keys - common - supported[package]
    if unknown:
        raise ValueError(f"unsupported flags for {package}: {sorted(unknown)}")


def gate_command(python, script, run):
    """The standalone gate accepts a native checkpoint, not an arbitrary arm."""
    cmd = [str(python), str(script)]
    if run:
        if not run.gate_directory:
            raise ValueError("missing native checkpoint for hardware gate")
        cmd.extend(["--model-dir", run.gate_directory, "--pairs", str(GATE_PAIRS)])
    return cmd
