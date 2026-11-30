"""Decision model scoring, setup verification, fitting, and benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

from ._common import acquire_hw_lock
from .builder import add_setup_weights_arguments, run_build_args
from .kev_mlx import Kev08bMlxBackend, Kev4bMlxBackend
from .laya_ane import LayaAneBackend
from .laya_hetero import LayaHeteroEngine, LayaMlxGpuBackend
from .paths import ensure_laya_dylib, resolve_kev_4b_dir, resolve_kev_dir, resolve_laya_dir

_SAMPLE_ITEMS = [
    (
        "Incident Report #402: Service auth-api experienced 502 errors for 14 minutes due to TLS certificate expiration on edge-lb-02.",
        {
            "id": "root_cause_match",
            "type": "noul",
            "instructions": "Does the incident report state that an expired TLS certificate caused the outage?",
            "criteria": {
                "false": "The report attributes the outage to another cause or contradicts TLS expiration.",
                "true": "The report explicitly states TLS certificate expiration caused the outage.",
            },
        },
        True,
    ),
    (
        "Quarterly Invoice #8812: Total due is $1,240.00 for cloud object storage (20 TB). Status: PAID via ACH.",
        {
            "id": "unpaid_balance",
            "type": "noul",
            "instructions": "Does the invoice state that payment is currently overdue and unpaid?",
            "criteria": {
                "false": "The invoice shows paid or settled status, not overdue.",
                "true": "The invoice explicitly shows an unpaid or overdue balance.",
            },
        },
        False,
    ),
    (
        "Clinical Triage Note: Patient reports 3 days of dry cough and fever of 38.6C; chest X-ray unremarkable; discharged with rest.",
        {
            "id": "admission_required",
            "type": "noul",
            "instructions": "Was the patient admitted to the intensive care unit?",
            "criteria": {
                "false": "The patient was discharged and not admitted to the ICU.",
                "true": "The patient was admitted to the ICU.",
            },
        },
        False,
    ),
]


def _parse_criteria(raw: str | None, qtype: str) -> Any:
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped.startswith(("{", "[")):
        return json.loads(stripped)
    if qtype in ("choice", "score"):
        return [part.strip() for part in stripped.split(",") if part.strip()]
    return json.loads(stripped)


def _profile_path(value: str | None) -> str | None:
    return None if value == "builtin" else value


def _cmd_score(args: argparse.Namespace) -> int:
    if args.backend is None:
        args.backend = "genrm" if args.profile is not None or args.answer is not None else "kev-0.8b"
    if args.profile and (args.backend not in ("genrm", "reward-model") or
                         (args.backend == "genrm" and args.type != "noul")):
        raise ValueError("--profile requires GenRM groundedness or the Skywork preference backend.")
    if args.answer is not None and (args.backend != "genrm" or args.type != "noul"):
        raise ValueError("--answer requires GenRM groundedness.")
    if args.backend == "genrm" and args.profile is not None and args.answer is None:
        raise ValueError("Supply the groundedness claim with --answer when using --profile.")
    qdef: dict[str, Any] = {
        "id": "cli_query",
        "type": args.type,
        "instructions": args.question,
    }
    crit = _parse_criteria(args.criteria, args.type)
    if crit is not None:
        qdef["criteria"] = crit

    with acquire_hw_lock(f"cli_score_{args.backend}"):
        t0 = time.perf_counter()
        if args.backend in ("laya-ane", "laya-gpu", "laya-hetero"):
            laya_dir = resolve_laya_dir(args.laya_dir, artifacts_dir=args.artifacts_dir)
            if args.backend == "laya-ane":
                laya: Any = LayaAneBackend(laya_dir)
            elif args.backend == "laya-gpu":
                laya = LayaMlxGpuBackend(args.laya_dir, batch_size=1)
            else:
                laya = LayaHeteroEngine(laya_dir=laya_dir, mode="hetero", profile="backfill")
            try:
                enc = laya.encode_item(args.state, qdef)
                if args.type == "noul":
                    p_true = laya.score_noul_batch([enc])[0]
                    probs = [1.0 - p_true, p_true]
                else:
                    probs = laya.score_choice_batch([enc])[0]
                payload: dict[str, Any] = {
                    "backend": args.backend,
                    "type": args.type,
                    "tokens": len(enc["ids"]),
                    "probs": probs,
                }
                if args.type == "noul":
                    payload["p_true"] = probs[1]
            finally:
                laya.close()
        elif args.backend == "kev-4b":
            kev4 = Kev4bMlxBackend(
                resolve_kev_4b_dir(args.kev_dir, artifacts_dir=args.artifacts_dir) if args.kev_dir else None,
                quant_mode=args.kev_quant,
                batch_docs=1,
            )
            try:
                probs, logits = kev4.score_multi_states([(args.state, [qdef])])[0][0]
                payload = {
                    "backend": f"kev-4b-{kev4.quant_mode}",
                    "type": args.type,
                    "probs": probs,
                    "logits": logits,
                }
                if args.type == "noul" and len(probs) >= 2:
                    payload["p_true"] = probs[1]
            finally:
                kev4.close()
        elif args.backend == "reward-model":
            from .reward_model import RewardModelScorer, load_reward_profile

            if not isinstance(crit, list) or not all(isinstance(value, str) for value in crit):
                raise ValueError("Supply 2 to 8 candidate responses in --criteria as a JSON array.")
            prompt = "\n\n".join(part for part in (args.state, args.question) if part)
            profile = load_reward_profile(_profile_path(args.profile))
            with RewardModelScorer(model_dir=args.reward_model_dir, local_files_only=True, profile=profile) as scorer:
                result, = scorer.score_best_of_k([(prompt, crit)])
            payload = {**asdict(result), "backend": args.backend, "type": args.type, "reason": result.abstain_reason}
        elif args.backend == "genrm":
            from .genrm import GenRMScorer, load_ragtruth_profile

            fitted_options = {"batch_size": 1} if args.answer is not None else {}
            with GenRMScorer(model_dir=getattr(args, "qwen_model_dir", None), **fitted_options) as genrm:
                if args.type == "noul":
                    decision = None
                    if args.answer is not None:
                        profile = load_ragtruth_profile(_profile_path(args.profile))
                        item = {"context": args.state, "query": args.question, "output": args.answer}
                        decision, = genrm.decide_ragtruth_faithfulness([item], profile=profile)
                        p_true = decision.probability_yes
                    else:
                        prompt = f"Context:\n{args.state}\n\nQuestion: {args.question}"
                        p_true = float(genrm.score_yes_no_logprob([prompt], verdict_suffix="Answer (Yes or No):")[0])
                    probs = [1.0 - p_true, p_true]
                    payload = {
                        "backend": "genrm",
                        "type": args.type,
                        "probs": probs,
                        "p_true": p_true,
                    }
                    if decision is not None:
                        payload.update(asdict(decision))
                else:
                    if isinstance(crit, dict):
                        opt_items = list(crit.items())
                        labels = [chr(ord("A") + i) for i in range(len(opt_items))]
                        opts_txt = "\n".join(f"{lbl}. {k}: {v}" for lbl, (k, v) in zip(labels, opt_items))
                    elif isinstance(crit, list) and crit:
                        labels = [chr(ord("A") + i) for i in range(len(crit))]
                        opts_txt = "\n".join(f"{lbl}. {v}" for lbl, v in zip(labels, crit))
                    else:
                        labels = ["A", "B"]
                        opts_txt = "A. Option A\nB. Option B"
                    prompt = (
                        f"Context:\n{args.state}\n\nQuestion: {args.question}\n\n"
                        f"Options:\n{opts_txt}"
                    )
                    probs = genrm.score_choice_logprob([prompt], labels)[0]
                    payload = {
                        "backend": "genrm",
                        "type": args.type,
                        "options": labels,
                        "probs": probs,
                    }
        else:
            kev = Kev08bMlxBackend(
                resolve_kev_dir(args.kev_dir, artifacts_dir=args.artifacts_dir) if args.kev_dir else None,
                quant_mode=args.kev_quant,
                batch_docs=1,
            )
            try:
                probs, logits = kev.score_multi_states([(args.state, [qdef])])[0][0]
                payload = {
                    "backend": f"kev-0.8b-{kev.quant_mode}",
                    "type": args.type,
                    "probs": probs,
                    "logits": logits,
                }
                if args.type == "noul" and len(probs) >= 2:
                    payload["p_true"] = probs[1]
            finally:
                kev.close()
        payload["latency_ms"] = round((time.perf_counter() - t0) * 1e3, 3)

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"backend={payload['backend']} type={args.type} probs={[round(p, 4) for p in payload['probs']]} ({payload['latency_ms']:.2f} ms)")
        if "verdict" in payload:
            print(f"verdict={payload['verdict']}" + (f" ({payload['reason']})" if payload.get("reason") else ""))
        if recovery := payload.get("refit_command") or payload.get("setup_action"):
            print(recovery)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from fast_shared.bench import check_system_quiescence

    args.backend = args.backend or ("genrm" if args.determinism else "all")
    if args.backend in ("genrm", "reward-model") or (args.determinism and args.backend == "all"):
        return _verify_fitted_profiles(args)
    warnings = check_system_quiescence()
    if warnings:
        print("System quiescence warnings:", *warnings, sep="\n  ", file=sys.stderr if args.json else sys.stdout)

    checks = {}
    if args.backend in ("all", "laya-ane"):
        laya_dir = resolve_laya_dir(args.laya_dir, artifacts_dir=args.artifacts_dir)
        has_local = (laya_dir / "laya_typed_s512_w8.mlmodelc").exists() or (laya_dir / "laya_typed_w8.mlmodelc").is_dir()
        if not has_local and args.backend == "all":
            print(f"[SKIP] Laya-Typed local ANE bundles not found in {laya_dir}", file=sys.stderr if args.json else sys.stdout)
        else:
            with acquire_hw_lock("cli_verify_laya"):
                dylib_p = ensure_laya_dylib()
                laya = LayaAneBackend(laya_dir, dylib_p, pipe_depth=4)
                try:
                    encs = [laya.encode_item(st, qd) for st, qd, _ in _SAMPLE_ITEMS]
                    plans = None
                    if not args.determinism:
                        plans = laya.inspect_compute_plans()
                        for bucket, (ane, gpu, cpu) in plans.items():
                            assert gpu == 0 and cpu == 0 and ane > 0, f"Non-pure ANE plan {bucket}: {(ane, gpu, cpu)}"
                    ps = laya.score_noul_batch(encs)
                    for i, ((_, _, exp), p) in enumerate(zip(_SAMPLE_ITEMS, ps)):
                        pred = p >= 0.5
                        assert pred == exp, f"Laya sample[{i}] expected {exp}, got P(true)={p:.4f}"
                    if args.determinism:
                        solo = [laya.score_noul_batch([enc])[0] for enc in reversed(encs)][::-1]
                        from ._determinism import behaviour_digest

                        assert behaviour_digest([(p,) for p in ps]) == behaviour_digest([(p,) for p in solo])
                    checks["laya-ane"] = {"plans": plans, "probabilities": ps, "passed": True}
                    if not args.json:
                        detail = f"plans={plans}" if plans is not None else "grouped and singleton score bits match"
                        print(f"[PASS] laya-ane {detail} probs={[round(p, 4) for p in ps]}")
                finally:
                    laya.close()

    if args.backend in ("all", "kev-0.8b"):
        kev_dir = resolve_kev_dir(args.kev_dir, artifacts_dir=args.artifacts_dir)
        has_local_kev = (kev_dir / "kev_meta.json").exists() or (kev_dir / "kev_meta_w8.json").exists()
        if not has_local_kev and args.backend == "all":
            print(f"[SKIP] Kev-0.8B local artifacts not found in {kev_dir}", file=sys.stderr if args.json else sys.stdout)
        else:
            with acquire_hw_lock("cli_verify_kev"):
                kev = Kev08bMlxBackend(kev_dir if has_local_kev else None, quant_mode=args.kev_quant, batch_docs=4)
                try:
                    pairs = [(st, [qd]) for st, qd, _ in _SAMPLE_ITEMS]
                    single = [kev.score_multi_states_noul([pair], batch_docs=1)[0][0][0] for pair in pairs]
                    batched = [res[0][0] for res in kev.score_multi_states_noul(pairs, batch_docs=len(pairs))]
                    diffs = [abs(a - b) for a, b in zip(single, batched)]
                    assert max(diffs) < 1e-2, f"Kev B=1 vs B={len(pairs)} drift too large: {diffs}"
                    for i, ((_, _, exp), p) in enumerate(zip(_SAMPLE_ITEMS, batched)):
                        assert (p >= 0.5) == exp, f"Kev sample[{i}] expected {exp}, got P(true)={p:.4f}"
                    checks["kev-0.8b"] = {"experimental": True, "largest_score_difference": max(diffs), "passed": True}
                    if not args.json:
                        print(f"[PASS] kev-0.8b experimental B=1 vs B={len(pairs)} max_diff={max(diffs):.6f}")
                finally:
                    kev.close()

    if not checks:
        print("No decision-model artifacts found to verify. Run 'decision-models setup-weights'.", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(checks, indent=2))
    return 0


def _verify_fitted_profiles(args: argparse.Namespace) -> int:
    from functools import partial
    from importlib.util import find_spec

    from . import _determinism_cases as fixture
    from ._determinism import judge_observations, reward_observations
    from .genrm import GenRMScorer, load_ragtruth_profile

    if args.profile and args.backend == "all":
        raise ValueError("Choose one backend when supplying --profile.")
    path = _profile_path(args.profile)
    outcomes = {}
    with acquire_hw_lock("cli_verify_fitted_profiles"):
        if args.backend in ("all", "genrm"):
            profile = load_ragtruth_profile(path)
            with GenRMScorer(model_dir=args.qwen_model_dir, batch_size=args.batch_size) as scorer:
                observe = partial(judge_observations, scorer, profile=profile)
                outcomes["genrm"] = _verify_observations(profile, fixture.JUDGE_CASES, fixture.JUDGE_SCORES, observe)
        if args.backend == "reward-model" or (args.backend == "all" and find_spec("mlx_lm") is not None):
            from .reward_model import RewardModelScorer, load_reward_profile

            profile = load_reward_profile(path)
            with RewardModelScorer(model_dir=args.reward_model_dir, local_files_only=True, profile=profile) as scorer:
                observe = partial(reward_observations, scorer)
                outcomes["reward-model"] = _verify_observations(
                    profile, fixture.REWARD_CASES, fixture.REWARD_SCORES, observe, preference=True,
                )
    if args.json:
        print(json.dumps(outcomes, indent=2))
    else:
        for backend, result in outcomes.items():
            verdict = "PASS" if result["passed"] else "FAIL"
            print(f"[{verdict}] {backend}: {result['setup_evidence']}, {result['item_count']} items")
            print(json.dumps(result["fingerprint"], sort_keys=True))
            print(f"Digest {result['behaviour_digest']}")
            print(f"Largest difference {result['largest_score_difference']:.6f}, changed verdicts {result['changed_verdicts']}")
            for explanation in result["setup_notes"] + result["failures"]:
                print(explanation)
            if not result["passed"] and result["refit_command"]:
                print(result["refit_command"])
    return int(not all(outcome["passed"] for outcome in outcomes.values()))


def _verify_observations(profile, cases, baselines, observe, *, preference=False):
    from ._determinism import compare_observations, shuffled_observations

    grouped = observe(cases)
    shuffled = shuffled_observations(cases, observe)
    baselines = (profile.fit_record or {}).get("behaviour_scores", baselines)
    return compare_observations(
        profile, [case["id"] for case in cases], grouped, shuffled, baselines, preference=preference,
    )


def _cmd_refit(args: argparse.Namespace) -> int:
    from dataclasses import replace
    from datetime import date
    from hashlib import sha256
    from functools import partial
    from math import log
    from tempfile import NamedTemporaryFile

    from ._common import confidence_margin_for_coverage
    from ._determinism import behaviour_digest, judge_observations, shuffled_observations
    from ._determinism_cases import JUDGE_CASES
    from .calibration import fit_noise_band, fit_oos_threshold
    from .genrm import GenRMScorer, load_ragtruth_profile

    if args.output.exists():
        raise FileExistsError(f"Profile output already exists: {args.output}")
    with args.fit_file.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not all(isinstance(row, dict) and all(isinstance(row.get(k), str) for k in ("id", "context", "query", "output"))
               and row["id"] and type(row.get("is_faithful")) is bool for row in rows):
        raise ValueError("Fit rows require id, context, query, output, and a boolean is_faithful.")
    ids = sorted(row["id"] for row in rows)
    labels = [row["is_faithful"] for row in rows]
    if len(set(labels)) != 2 or len(set(ids)) != len(ids):
        raise ValueError("Fit needs distinct IDs and both grounded and ungrounded labels.")
    baseline = load_ragtruth_profile()
    numeric = replace(baseline, fingerprint=None, verified_on=None, behaviour_digest=None)
    with acquire_hw_lock("cli_refit_judge"), GenRMScorer(model_dir=args.qwen_model_dir, batch_size=1) as scorer:
        fit = scorer.decide_ragtruth_faithfulness(rows, profile=numeric)
        observe = partial(judge_observations, scorer, profile=numeric)
        controls = observe(JUDGE_CASES)
        repeat = shuffled_observations(JUDGE_CASES, observe)
    fingerprint = fit[0].fingerprint
    if fingerprint is None or any(row.fingerprint != fingerprint for row in [*fit, *controls, *repeat]):
        raise ValueError("Fit and control inputs must resolve to one observable prefill setup.")
    vectors = [row.scores for row in controls]
    digest = behaviour_digest(vectors)
    if digest != behaviour_digest([row.scores for row in repeat]):
        raise ValueError("The current setup changed score bits between batch shapes. Fix that before fitting.")
    probability = fit_oos_threshold([row.probability_yes for row in fit], labels, metric="macro_f1")
    threshold = log(probability / (1.0 - probability))
    band = fit_noise_band([[row.scores[0] for row in arm] for arm in (controls, repeat)], score_step=0.125)
    distances = [abs(row.score - threshold) for row in fit]
    margin = confidence_margin_for_coverage(distances, 0.75, noise_band=band)
    saved = replace(
        baseline, threshold=threshold, noise_band=band, confidence_margin=margin, fingerprint=fingerprint,
        behaviour_digest=digest, verified_on=({key: fingerprint[key] for key in ("chip_family", "mlx_version", "macos_build")},),
    )
    verdicts = [saved.decide(row.score, fingerprint=fingerprint, behaviour_digest=digest).verdict for row in fit]
    answered = sum(verdict != "uncertain" for verdict in verdicts)
    hits = sum(verdict == ("yes" if truth else "no") for verdict, truth in zip(verdicts, labels, strict=True))
    saved = replace(saved, fit_record={
        "dataset": "caller-supplied", "split": "fit", "date": date.today().isoformat(), "n": len(fit),
        "ids_sha256": sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        "coverage": answered / len(fit), "accuracy_on_answered": hits / answered if answered else None,
        "flips": 0, "behaviour_scores": vectors,
    })
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(saved.to_dict(), stream, indent=2)
            stream.write("\n")
        args.output.hardlink_to(temporary)
    finally:
        if temporary is not None:
            temporary.unlink()
    print(f"Saved {answered}/{len(fit)} answered fit profile to {args.output}.")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    items = [(_SAMPLE_ITEMS[i % len(_SAMPLE_ITEMS)][0], _SAMPLE_ITEMS[i % len(_SAMPLE_ITEMS)][1]) for i in range(args.n)]
    results: dict[str, Any] = {}

    if args.backend in ("all", "laya-ane"):
        laya_dir = resolve_laya_dir(args.laya_dir, artifacts_dir=args.artifacts_dir)
        if (laya_dir / "laya_typed_s512_w8.mlmodelc").exists() or (laya_dir / "laya_typed_w8.mlmodelc").is_dir():
            with acquire_hw_lock("cli_bench_laya"):
                laya = LayaAneBackend(laya_dir, ensure_laya_dylib(), pipe_depth=4)
                try:
                    encs = [laya.encode_item(st, qd) for st, qd in items]
                    _ = laya.score_noul_batch(encs[: min(4, len(encs))])
                    t0 = time.perf_counter()
                    _ = laya.score_noul_batch(encs)
                    dt = time.perf_counter() - t0
                    results["laya_ane"] = {
                        "n_questions": len(encs),
                        "elapsed_sec": round(dt, 4),
                        "ms_per_question": round((dt * 1e3) / len(encs), 2),
                        "q_per_sec": round(len(encs) / max(dt, 1e-9), 2),
                    }
                finally:
                    laya.close()

    if args.backend in ("all", "laya-hetero"):
        laya_dir = resolve_laya_dir(args.laya_dir, artifacts_dir=args.artifacts_dir)
        if args.backend == "laya-hetero" or (laya_dir / "laya_typed_s512_w8.mlmodelc").exists():
            with acquire_hw_lock("cli_bench_laya_hetero"):
                het = LayaHeteroEngine(laya_dir=laya_dir, mode="hetero", profile="backfill")
                try:
                    encs = [het.encode_item(st, qd) for st, qd in items]
                    _ = het.score_noul_batch(encs[: min(4, len(encs))])
                    t0 = time.perf_counter()
                    _ = het.score_noul_batch(encs)
                    dt = time.perf_counter() - t0
                    results["laya_hetero"] = {
                        "n_questions": len(encs),
                        "elapsed_sec": round(dt, 4),
                        "ms_per_question": round((dt * 1e3) / len(encs), 2),
                        "q_per_sec": round(len(encs) / max(dt, 1e-9), 2),
                    }
                finally:
                    het.close()

    if args.backend in ("all", "kev-0.8b"):
        kev_dir = resolve_kev_dir(args.kev_dir, artifacts_dir=args.artifacts_dir)
        if (kev_dir / "kev_meta.json").exists() or (kev_dir / "kev_meta_w8.json").exists() or args.backend == "kev-0.8b":
            with acquire_hw_lock("cli_bench_kev"):
                has_local = (kev_dir / "kev_meta.json").exists() or (kev_dir / "kev_meta_w8.json").exists()
                kev = Kev08bMlxBackend(kev_dir if has_local else None, quant_mode=args.kev_quant, batch_docs=args.batch_docs)
                try:
                    pairs = [(st, [qd]) for st, qd in items]
                    _ = kev.score_multi_states_noul(pairs[: min(2, len(pairs))])
                    t0 = time.perf_counter()
                    _ = kev.score_multi_states_noul(pairs)
                    dt = time.perf_counter() - t0
                    results["kev_08b"] = {
                        "quant_mode": kev.quant_mode,
                        "batch_docs": args.batch_docs,
                        "n_questions": len(pairs),
                        "elapsed_sec": round(dt, 4),
                        "ms_per_question": round((dt * 1e3) / len(pairs), 2),
                        "q_per_sec": round(len(pairs) / max(dt, 1e-9), 2),
                    }
                finally:
                    kev.close()

    print(json.dumps(results, indent=2))
    return 0 if results else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="decision-models", description="fast-decision-models ANE + MLX CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sw = sub.add_parser("setup-weights", help="Compile native dylib and/or build CoreML ANE / MLX W8 weights")
    add_setup_weights_arguments(sw)
    sw.set_defaults(func=run_build_args)

    sc = sub.add_parser("score", help="Check groundedness, choose a label, or compare candidates")
    sc.add_argument(
        "--backend", choices=("laya-ane", "laya-gpu", "laya-hetero", "kev-0.8b", "kev-4b", "genrm", "reward-model"),
        help="GenRM for groundedness, Laya for labels, Skywork for preference, Kev experimental",
    )
    sc.add_argument("--type", choices=("noul", "choice", "score"), default="noul")
    sc.add_argument("--question", required=True)
    sc.add_argument("--criteria", default=None, help="JSON object/array or comma-separated options")
    sc.add_argument("--state", required=True)
    sc.add_argument("--artifacts-dir", default=None)
    sc.add_argument("--laya-dir", default=None)
    sc.add_argument("--kev-dir", default=None)
    sc.add_argument("--qwen-model-dir", default=None, help="Optional local Qwen3.5 model dir for --backend genrm")
    sc.add_argument("--reward-model-dir", type=Path, help="Optional local Skywork snapshot")
    sc.add_argument("--profile", metavar="PATH", help="Load a fitted JSON profile or use 'builtin'")
    sc.add_argument("--answer", help="Candidate answer to check against --state and --question")
    sc.add_argument("--kev-quant", choices=("auto", "w8", "w4", "bf16"), default="auto")
    sc.add_argument("--json", action="store_true")
    sc.set_defaults(func=_cmd_score)

    vf = sub.add_parser("verify", help="Verify ANE ComputePlan, B=1 vs batched parity, and scoring sanity")
    vf.add_argument("--backend", choices=("all", "laya-ane", "kev-0.8b", "genrm", "reward-model"))
    vf.add_argument("--artifacts-dir", default=None)
    vf.add_argument("--laya-dir", default=None)
    vf.add_argument("--kev-dir", default=None)
    vf.add_argument("--kev-quant", choices=("auto", "w8", "w4", "bf16"), default="auto")
    vf.add_argument("--determinism", action="store_true", help="Check grouped and shuffled singleton scores")
    vf.add_argument("--json", action="store_true")
    vf.add_argument("--profile", metavar="PATH", help="Profile to verify, defaulting to the shipped profile")
    vf.add_argument("--batch-size", type=int, default=1, help="GenRM batch size used for the check")
    vf.add_argument("--qwen-model-dir", type=Path)
    vf.add_argument("--reward-model-dir", type=Path)
    vf.set_defaults(func=_cmd_verify)

    rt = sub.add_parser("refit", help="Fit a groundedness profile on local labelled JSONL")
    rt.add_argument("--backend", choices=("genrm",), default="genrm")
    rt.add_argument("--fit-file", type=Path, required=True)
    rt.add_argument("--output", type=Path, required=True)
    rt.add_argument("--qwen-model-dir", type=Path)
    rt.set_defaults(func=_cmd_refit)

    bn = sub.add_parser("bench", help="Benchmark ANE, Hetero, and/or MLX throughput on synthetic typed queries")
    bn.add_argument("--backend", choices=("all", "laya-ane", "laya-hetero", "kev-0.8b"), default="all")
    bn.add_argument("--n", type=int, default=24)
    bn.add_argument("--batch-docs", type=int, default=8)
    bn.add_argument("--artifacts-dir", default=None)
    bn.add_argument("--laya-dir", default=None)
    bn.add_argument("--kev-dir", default=None)
    bn.add_argument("--kev-quant", choices=("auto", "w8", "w4", "bf16"), default="auto")
    bn.set_defaults(func=_cmd_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    from fast_shared.hw_check import warn_if_untested_hardware

    parser = build_parser()
    args = parser.parse_args(argv)
    warn_if_untested_hardware()
    try:
        return int(args.func(args))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"decision-models: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
