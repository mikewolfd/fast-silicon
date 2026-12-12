"""Freeze cached Qwen4 extraction/tool inputs for diagnostic ABBA runs. No MLX initialization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex

import benchmark_outcomes as bench
from bench_lib import strict
from bench_lib.observations import TOOL_CHECK, case_identity
from fast_shared.outcome_eval.qualification import policy_hash, qwen4_policy


def request_digests(tokenizer, extraction, tools):
    """Predict the two generation calls using the same public tokenizer as the engine."""
    from fast_shared._codec_trace import request_digest

    def digest(system, prompts, schemas, limit):
        inputs = [
            list(tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                tools=None, tokenize=True, enable_thinking=False, reasoning_effort="off", preserve_thinking=True,
            ))
            for prompt in prompts
        ]
        return request_digest(inputs, schemas, max_tokens=limit, temperature=0, thinking=False,
                              whitespace_flexible=True)

    return [
        digest(bench.EXTRACTION_SYSTEM, map(bench._format_liquidai_prompt, extraction),
               [item["schema"] for item in extraction], 512),
        digest(bench.TOOL_SYSTEM, map(bench._format_bfcl_prompt, tools),
               [bench.build_bfcl_response_schema(item["functions"]) for item in tools], 384),
    ]


def freeze(model_dir, *, profile="medium-2m", batch=1, candidate_batch=None, limit_bytes=None,
           packs=None, baseline="native", candidate="control"):
    root = strict.worker_model(model_dir)
    config = json.loads((root / "config.json").read_text())
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or not all((root / name).is_file() for name in (*shards, "tiktoken.model")):
        raise ValueError("incomplete local Qwen4 snapshot")
    if batch < 1 or (candidate_batch is not None and candidate_batch < 1):
        raise ValueError("batch sizes must be positive")
    lock, sha = bench.load_lockfile(None)
    _, datasets, gauntlet = bench._resolve_gauntlet_slice(profile)
    data = dict(lock=lock, cache_dir=bench.resolve_cache_dir(None), local_files_only=True, tier="tier1")
    extraction = bench.load_liquidai_extraction(**data)
    tools = bench.load_bfcl_v3(**data)
    if datasets is not None:
        extraction = bench.filter_list_by_gauntlet(extraction, "liquidai_extraction", datasets)
        tools = bench.filter_list_by_gauntlet(tools, "bfcl_v3", datasets)
    if not extraction or not tools:
        raise ValueError("missing required extraction or tool cases")
    largest = max(batch, candidate_batch or batch)
    if largest > min(len(extraction), len(tools)):
        raise ValueError(
            f"B={largest} needs at least {largest} cases per capability. "
            f"{profile} has {len(extraction)} extraction and {len(tools)} tool cases."
        )
    names = {"liquidai_extraction": extraction, "bfcl_v3": tools}
    suite = case_identity("", "cat4", "mlx", "on", **names)
    suite.pop("arm_label")
    suite.update(package="fast-qwen4", min_score=0, max_loss=0.01,
                 slice_hash=strict.fingerprint([suite["item_ids"], suite["source_ids"]]))
    # Neither these published slices nor arbitrary tie margins authorize ranking.
    policy = qwen4_policy(names, blind=False, speed_tie_fraction=0, memory_tie_bytes=0)
    host = strict.host_metadata()
    strict.check_qwen4_slots(host["capacity_bytes"], largest)
    limit = host["capacity_bytes"] * 78 // 100
    if limit_bytes is not None:
        limit = min(limit, limit_bytes)
    flags = shlex.join(["--model-dir", str(root)]) + (
        " --categories 4 --kv-mode bf16 --indexer-mode bf16 --gdn-state-mode fp32"
        " --fp32-router --mtp off --cold-expert-offload off --ple-mmap on"
    )
    layers = config["text_config"]["num_hidden_layers"]
    execution = {}
    arms = []
    for name, slots in ((baseline, batch), (candidate, candidate_batch or batch)):
        arm_flags = ["--batch-size", str(slots)]
        spec = {"overlays": {}, "layers": layers, "offload_ratio": 0.0, "backends": ["mlx", "metal"]}
        if name in ("e8", "l5"):
            if packs is None:
                raise ValueError("specify a generated --packs directory")
            directory = packs.resolve() / name
            receipt = json.loads((directory.parent / "receipt.json").read_text())
            if receipt["revision"] != root.name or receipt["layers"] != layers:
                raise ValueError("pack source revision or coverage differs from checkpoint")
            spec["pack_hashes"] = {name: strict.pack_identity(name, directory, verify=True)}
            spec["overlays"] = {name: list(range(layers))}
            spec["backends"].append("nax" if "M5" in host["chip"] else "simdgroup")
            arm_flags.extend([f"--{name}-dir", str(directory)])
        execution[name] = spec
        arms.append((name, shlex.join(arm_flags)))
    merged = bench._paired_flags(flags, arms, [])
    workload = argparse.Namespace(tier="tier1", slice=profile, max_items=None)
    from fast_qwen4.tokenizer import Qwen4Tokenizer

    manifest = {
        "tool_check": TOOL_CHECK,
        "request_digests": request_digests(Qwen4Tokenizer(root), extraction, tools),
        "version": 1, "baseline": arms[0][0], "repeats": 2, "suites": [suite],
        "arms": {k: strict.config_hash(bench._parse_extra_flags(shlex.split(v), qualify=True))
                 for k, v in merged.items()},
        "execution": execution,
        "host": host, "capacity_bytes": host["capacity_bytes"], "limit_bytes": limit,
        "workload_hash": strict.workload_hash(workload, sha, gauntlet),
        "inputs_hash": strict.fingerprint([extraction, tools]),
        "policy": policy, "policy_hash": policy_hash(policy), **strict.model_identity(root),
    }
    return manifest, ["--packages", "fast-qwen4", "--local-files-only", "--slice", profile,
                      "--extra-args=" + flags, "--abba-rounds", "2", "--abba-compare",
                      *(f"{name}:{options}" for name, options in arms)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--profile", choices=("medium-2m", "standard", "text-2m", "default"), default="medium-2m")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--candidate-batch", type=int)
    parser.add_argument("--limit-bytes", type=int)
    parser.add_argument("--packs", type=Path)
    parser.add_argument("--baseline", choices=("native", "e8", "l5"), default="native")
    parser.add_argument("--candidate", choices=("control", "e8", "l5"), default="control")
    parser.add_argument("--run-screen", action="store_true",
                        help="Run the frozen public screen immediately inside the benchmark worker")
    args = parser.parse_args()
    if args.baseline == args.candidate:
        parser.error("give the two arms separate names")
    if args.run_screen and args.manifest.with_suffix(".report.json").exists():
        parser.error("choose a fresh report path")
    manifest, command = freeze(args.model_dir, profile=args.profile, batch=args.batch,
                               candidate_batch=args.candidate_batch, limit_bytes=args.limit_bytes,
                               packs=args.packs, baseline=args.baseline, candidate=args.candidate)
    argv = ["run", "--qualify", "--qualification-manifest", str(args.manifest),
            "--json-out", str(args.manifest.with_suffix(".report.json")), *command]
    parsed = bench.build_parser().parse_args(argv)
    args.manifest.parent.mkdir(exist_ok=True, parents=True)
    with args.manifest.open("x") as stream:
        json.dump(manifest, stream, indent=2)
    strict.manifest_for(parsed)
    print(shlex.join([".venv/bin/python", "scripts/benchmark_outcomes.py", *argv]), flush=True)
    if args.run_screen:
        return bench.main(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
