"""Decision model scoring, setup verification, fitting, and benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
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


def _write_json_atomic(output: Path, payload: Mapping[str, Any]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        output.hardlink_to(temporary)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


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
            kev4_kw = {"prompt_first": True} if bool(getattr(args, "prompt_first", False)) else {}
            kev4 = Kev4bMlxBackend(
                resolve_kev_4b_dir(args.kev_dir, artifacts_dir=args.artifacts_dir) if args.kev_dir else None,
                quant_mode=args.kev_quant,
                batch_docs=1,
                **kev4_kw,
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
            bd_kw = {"behaviour_digest": args.behaviour_digest} if getattr(args, "behaviour_digest", None) is not None else {}
            with RewardModelScorer(model_dir=args.reward_model_dir, local_files_only=True, profile=profile) as scorer:
                result, = scorer.score_best_of_k([(prompt, crit)], **bd_kw)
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
                        bd_kw = (
                            {"behaviour_digest": args.behaviour_digest}
                            if getattr(args, "behaviour_digest", None) is not None
                            else {}
                        )
                        if bool(getattr(args, "prompt_first", False)):
                            bd_kw["prompt_order"] = "prompt_first"
                        decision, = genrm.decide_ragtruth_faithfulness(
                            [item], profile=profile, **bd_kw
                        )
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
            kev_kw = {"prompt_first": True} if bool(getattr(args, "prompt_first", False)) else {}
            kev = Kev08bMlxBackend(
                resolve_kev_dir(args.kev_dir, artifacts_dir=args.artifacts_dir) if args.kev_dir else None,
                quant_mode=args.kev_quant,
                batch_docs=1,
                **kev_kw,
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


_CERTIFIABLE_VERSION_FIELDS = frozenset({"macos_build", "mlx_version", "mlx_lm_version", "transformers_version"})


def _certify_verified_profile(profile, outcome: Mapping[str, Any], grouped, shuffled, cases, baselines, *, preference: bool):
    from dataclasses import replace
    from datetime import date

    from ._determinism import compare_observations

    if not outcome["score_bits_identical"]:
        raise ValueError("Cannot certify profile: grouped and shuffled singleton score bits differ.")
    if not outcome["digest_matches"]:
        raise ValueError("Cannot certify profile: observed behaviour digest does not match baseline.")
    if outcome["changed_answered_verdicts"]:
        raise ValueError("Cannot certify profile: an answered verdict changed from baseline.")
    observed_fp = outcome["fingerprint"]
    pinned_fp = profile.fingerprint or {}
    if not isinstance(observed_fp, Mapping) or observed_fp.keys() != pinned_fp.keys():
        raise ValueError("Cannot certify profile: observed runtime fingerprint keys do not match profile.")
    for key, expected_val in pinned_fp.items():
        if key in _CERTIFIABLE_VERSION_FIELDS:
            continue
        if type(observed_fp[key]) is not type(expected_val) or observed_fp[key] != expected_val:
            raise ValueError(f"Cannot certify profile: field {key!r} changed ({observed_fp[key]!r} != {expected_val!r}).")

    new_setup = {k: observed_fp[k] for k in ("chip_family", "mlx_version", "macos_build") if k in observed_fp}
    existing = [dict(row) for row in (profile.verified_on or ())]
    if new_setup and new_setup not in existing:
        existing.append(new_setup)
    certified = replace(
        profile,
        fingerprint=dict(observed_fp),
        verified_on=tuple(existing),
        fit_record={
            **(profile.fit_record or {}),
            "certified_from_digest": outcome["behaviour_digest"],
            "certified_date": date.today().isoformat(),
        },
    )
    rechecked = compare_observations(
        certified, [case["id"] for case in cases], grouped, shuffled, baselines, preference=preference,
    )
    return certified, rechecked


def _select_genrm_fixture(profile: Any, fixture_mode: str, fixture_mod: Any) -> tuple[Any, Any]:
    use_v2 = fixture_mode == "v2" or (
        fixture_mode == "auto" and profile.behaviour_digest == fixture_mod.JUDGE_DIGEST_V2
    )
    if use_v2:
        return fixture_mod.JUDGE_CASES_V2, fixture_mod.JUDGE_SCORES_V2
    return fixture_mod.JUDGE_CASES, fixture_mod.JUDGE_SCORES


def _verify_fitted_profiles(args: argparse.Namespace) -> int:
    from functools import partial
    from importlib.util import find_spec

    from . import _determinism_cases as fixture
    from ._determinism import judge_observations, reward_observations
    from .genrm import GenRMScorer, load_ragtruth_profile

    fixture_mode = getattr(args, "fixture", "auto") or "auto"
    if fixture_mode not in ("auto", "v1", "v2"):
        raise ValueError(f"Unsupported fixture {fixture_mode!r}; expected 'auto', 'v1', or 'v2'.")
    if args.backend == "reward-model" and fixture_mode == "v2":
        raise ValueError("--fixture v2 is only supported for --backend genrm.")

    write_profile: Path | None = getattr(args, "write_profile", None)
    if write_profile is not None:
        if not args.determinism:
            raise ValueError("--write-profile requires --determinism.")
        if args.backend not in ("genrm", "reward-model"):
            raise ValueError("Choose --backend genrm or reward-model when using --write-profile.")
        if write_profile.exists():
            raise FileExistsError(f"Profile output already exists: {write_profile}")
    if args.profile and args.backend == "all":
        raise ValueError("Choose one backend when supplying --profile.")
    path = _profile_path(args.profile)
    outcomes = {}
    captures: dict[str, tuple[Any, Any, Any, Any, Any, bool]] = {}
    with acquire_hw_lock("cli_verify_fitted_profiles"):
        if args.backend in ("all", "genrm"):
            profile = load_ragtruth_profile(path)
            cases, baselines = _select_genrm_fixture(profile, fixture_mode, fixture)
            with GenRMScorer(model_dir=args.qwen_model_dir, batch_size=args.batch_size) as scorer:
                observe = partial(judge_observations, scorer, profile=profile)
                out, cap = _verify_observations_with_capture(
                    profile, cases, baselines, observe,
                )
                outcomes["genrm"] = out
                captures["genrm"] = (profile, *cap, False)
        if args.backend == "reward-model" or (args.backend == "all" and find_spec("mlx_lm") is not None):
            from .reward_model import RewardModelScorer, load_reward_profile

            profile = load_reward_profile(path)
            with RewardModelScorer(model_dir=args.reward_model_dir, local_files_only=True, profile=profile) as scorer:
                observe = partial(reward_observations, scorer)
                out, cap = _verify_observations_with_capture(
                    profile, fixture.REWARD_CASES, fixture.REWARD_SCORES, observe, preference=True,
                )
                outcomes["reward-model"] = out
                captures["reward-model"] = (profile, *cap, True)
    if write_profile is not None:
        if args.backend not in outcomes:
            raise ValueError(f"Backend {args.backend!r} produced no verification outcome.")
        prof, grouped, shuffled, cases, baselines, pref = captures[args.backend]
        certified, rechecked = _certify_verified_profile(
            prof, outcomes[args.backend], grouped, shuffled, cases, baselines, preference=pref,
        )
        _write_json_atomic(write_profile, certified.to_dict())
        rechecked["written_profile"] = str(write_profile)
        outcomes[args.backend] = rechecked
    if args.json:
        print(json.dumps(outcomes, indent=2))
    else:
        for backend, result in outcomes.items():
            verdict = "PASS" if result["passed"] else "FAIL"
            print(f"[{verdict}] {backend}: {result['setup_evidence']}, {result['item_count']} items")
            print(json.dumps(result["fingerprint"], sort_keys=True))
            print(f"Digest {result['behaviour_digest']}")
            print(f"Largest difference {result['largest_score_difference']:.6f}, changed verdicts {result['changed_verdicts']}")
            if "written_profile" in result:
                print(f"Certified profile written to {result['written_profile']}")
            for explanation in result["setup_notes"] + result["failures"]:
                print(explanation)
            if not result["passed"] and result["refit_command"]:
                print(result["refit_command"])
    return int(not all(outcome["passed"] for outcome in outcomes.values()))


def _verify_observations_with_capture(profile, cases, baselines, observe, *, preference=False):
    from ._determinism import compare_observations, shuffled_observations

    grouped = observe(cases)
    shuffled = shuffled_observations(cases, observe)
    recorded_scores = (profile.fit_record or {}).get("behaviour_scores")
    if recorded_scores is not None and len(recorded_scores) == len(cases):
        baselines = recorded_scores
    result = compare_observations(
        profile, [case["id"] for case in cases], grouped, shuffled, baselines, preference=preference,
    )
    return result, (grouped, shuffled, cases, baselines)


def _verify_observations(profile, cases, baselines, observe, *, preference=False):
    return _verify_observations_with_capture(profile, cases, baselines, observe, preference=preference)[0]


def _check_fit_fingerprints(fit_rows, control_fp: Mapping[str, Any], *, allow_default_short_prefill: bool) -> None:
    for row in fit_rows:
        fp = row.fingerprint
        if not isinstance(fp, Mapping) or fp.keys() != control_fp.keys():
            raise ValueError("Fit and control inputs must resolve to one observable prefill setup.")
        for key, expected in control_fp.items():
            actual = fp[key]
            if allow_default_short_prefill and key == "prefill_mode" and actual in (expected, "default"):
                continue
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError("Fit and control inputs must resolve to one observable prefill setup.")


def _cmd_refit(args: argparse.Namespace) -> int:
    from dataclasses import replace
    from datetime import date
    from hashlib import sha256
    from functools import partial

    from ._common import confidence_margin_for_coverage
    from ._determinism import behaviour_digest, judge_observations, reward_observations, shuffled_observations
    from ._determinism_cases import JUDGE_CASES, REWARD_CASES
    from .calibration import fit_conformal_margin, fit_score_threshold
    from .genrm import GenRMScorer, load_ragtruth_profile

    if args.output.exists():
        raise FileExistsError(f"Profile output already exists: {args.output}")
    explicit_band = getattr(args, "noise_band", None)
    if explicit_band is not None and (not math.isfinite(explicit_band) or explicit_band < 0.0):
        raise ValueError("--noise-band must be a finite, non-negative number.")
    coverage = getattr(args, "coverage", None)
    target_error = getattr(args, "target_error", None)
    delta = getattr(args, "delta", 0.05)
    multiple_testing = getattr(args, "multiple_testing", "bonferroni")
    if coverage is not None and target_error is not None:
        raise ValueError("Pass either --coverage or --target-error, not both.")
    if coverage is not None and (not math.isfinite(coverage) or not (0.0 < coverage <= 1.0)):
        raise ValueError("--coverage must lie in (0, 1].")
    if target_error is not None and (not math.isfinite(target_error) or not (0.0 < target_error < 1.0)):
        raise ValueError("--target-error must lie strictly in (0, 1).")

    with args.fit_file.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("Fit file cannot be empty.")

    if args.backend == "kev":
        import numpy as np

        from .calibration import check_probability_validity, fit_calibrated_profile

        soft_weight = float(getattr(args, "soft_weight", 0.5))
        if not math.isfinite(soft_weight) or not (0.0 <= soft_weight <= 1.0):
            raise ValueError("--soft-weight must lie in [0, 1].")
        min_type_samples = int(getattr(args, "min_type_samples", 10))
        if min_type_samples < 1:
            raise ValueError("--min-type-samples must be >= 1.")
        scores_are_probs = bool(getattr(args, "from_probs", False))

        qtypes: list[str] = []
        raw_vecs: list[list[float]] = []
        row_is_prob: list[bool] = []
        raw_softs: list[list[float] | None] = []
        raw_hard: list[int | None] = []

        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"Kev fit row {idx} must be a JSON object.")
            raw_qt = row.get("qtype") if row.get("qtype") is not None else row.get("type")
            if not isinstance(raw_qt, str) or not raw_qt.strip():
                raise ValueError(f"Kev fit row {idx} requires a non-empty string qtype.")
            qtypes.append(raw_qt.strip())

            if "logits" in row and row["logits"] is not None:
                vec_raw, is_prob = row["logits"], False
            elif "scores" in row and row["scores"] is not None:
                vec_raw, is_prob = row["scores"], scores_are_probs
            elif "probs" in row and row["probs"] is not None:
                vec_raw, is_prob = row["probs"], True
            else:
                raise ValueError(f"Kev fit row {idx} requires logits, scores, or probs.")
            if not isinstance(vec_raw, list) or len(vec_raw) < 2 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))
                for v in vec_raw
            ):
                raise ValueError(f"Kev fit row {idx} requires a finite list of >=2 scores/logits.")
            vec = [float(v) for v in vec_raw]
            raw_vecs.append(vec)
            row_is_prob.append(is_prob)

            st_val = row.get("soft_target")
            if st_val is not None:
                if not isinstance(st_val, list) or len(st_val) != len(vec) or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))
                    for v in st_val
                ):
                    raise ValueError(f"Kev fit row {idx} soft_target must match vector length {len(vec)}.")
                raw_softs.append([float(v) for v in st_val])
            else:
                raw_softs.append(None)

            lbl_val = row.get("label") if row.get("label") is not None else row.get("gold_idx")
            if lbl_val is not None:
                if type(lbl_val) is not int or not (0 <= lbl_val < len(vec)):
                    raise ValueError(f"Kev fit row {idx} label must be an integer in [0, {len(vec)}).")
                raw_hard.append(lbl_val)
            else:
                raw_hard.append(None)

            if raw_softs[-1] is None and raw_hard[-1] is None:
                raise ValueError(f"Kev fit row {idx} requires soft_target and/or integer label.")

        if all(not flag for flag in row_is_prob):
            use_logits = True
            vectors: list[Any] = raw_vecs
        elif all(flag for flag in row_is_prob):
            use_logits = False
            vectors = raw_vecs
        else:
            raise ValueError(
                "Kev fit file cannot mix probability rows and raw logit rows; use one consistent representation."
            )

        all_soft = all(s is not None for s in raw_softs)
        none_soft = all(s is None for s in raw_softs)
        all_hard = all(h is not None for h in raw_hard)
        none_hard = all(h is None for h in raw_hard)

        eff_soft_targets: Any = None
        eff_hard_labels: Any = None
        if all_soft and all_hard:
            eff_soft_targets = raw_softs
            eff_hard_labels = raw_hard
        elif all_soft and none_hard:
            eff_soft_targets = raw_softs
        elif none_soft and all_hard:
            eff_hard_labels = raw_hard
        else:
            blended_rows: list[np.ndarray] = []
            for vec, st, hl in zip(raw_vecs, raw_softs, raw_hard, strict=True):
                if st is not None and hl is not None:
                    s_arr = check_probability_validity(st)
                    h_arr = np.zeros((len(vec),), dtype=np.float64)
                    h_arr[hl] = 1.0
                    blended_rows.append(soft_weight * s_arr + (1.0 - soft_weight) * h_arr)
                elif st is not None:
                    blended_rows.append(check_probability_validity(st))
                else:
                    assert hl is not None
                    h_arr = np.zeros((len(vec),), dtype=np.float64)
                    h_arr[hl] = 1.0
                    blended_rows.append(h_arr)
            eff_soft_targets = blended_rows

        prof = fit_calibrated_profile(
            model_id=str(getattr(args, "model_id", "kev") or "kev"),
            task_key=str(getattr(args, "task_key", "multi_type") or "multi_type"),
            method="temperature",
            values=None if use_logits else vectors,
            logit_vectors=vectors if use_logits else None,
            from_probs=not use_logits,
            qtypes=qtypes,
            soft_targets=eff_soft_targets,
            hard_labels=eff_hard_labels,
            soft_weight=soft_weight,
            min_type_samples=min_type_samples,
        )
        type_counts: dict[str, int] = {}
        for qt in qtypes:
            type_counts[qt] = type_counts.get(qt, 0) + 1
        kev_fit_record: dict[str, Any] = {
            "dataset": "caller-supplied",
            "split": "fit",
            "date": date.today().isoformat(),
            "n": len(rows),
            "qtype_counts": dict(sorted(type_counts.items())),
            "soft_weight": float(soft_weight),
            "min_type_samples": int(min_type_samples),
        }
        saved_kev = replace(prof, fit_record=kev_fit_record)
        _write_json_atomic(args.output, saved_kev.to_dict())
        print(
            f"Saved kev two-level temperature profile ({len(rows)} rows, "
            f"T_head={saved_kev.temperature:.4f}, types={len(saved_kev.type_temperatures or {})}) to {args.output}."
        )
        return 0

    if args.backend == "reward-model":
        from .reward_model import RewardModelScorer, load_reward_profile

        if not all(
            isinstance(row, dict)
            and isinstance(row.get("id"), str) and row["id"]
            and isinstance(row.get("prompt"), str)
            and isinstance(row.get("candidates"), list) and 2 <= len(row["candidates"]) <= 8
            and all(isinstance(cand, str) for cand in row["candidates"])
            and type(row.get("gold_idx")) is int and 0 <= row["gold_idx"] < len(row["candidates"])
            for row in rows
        ):
            raise ValueError("Preference fit rows require id, prompt, 2..8 string candidates, and integer gold_idx.")
        ids = sorted(row["id"] for row in rows)
        if len(set(ids)) != len(ids):
            raise ValueError("Preference fit rows require distinct IDs.")
        gold_idxs = [int(row["gold_idx"]) for row in rows]
        baseline = load_reward_profile()
        numeric = replace(baseline, fingerprint=None, verified_on=None, behaviour_digest=None)
        with acquire_hw_lock("cli_refit_reward"), RewardModelScorer(
            model_dir=args.reward_model_dir, local_files_only=True, profile=numeric,
        ) as scorer:
            fit = scorer.score_best_of_k(rows)
            observe = partial(reward_observations, scorer)
            controls = observe(REWARD_CASES)
            repeat = shuffled_observations(REWARD_CASES, observe)
        fingerprint = controls[0].fingerprint if controls else None
        if fingerprint is None or any(row.fingerprint != fingerprint for row in [*fit, *controls, *repeat]):
            raise ValueError("Fit and control inputs must resolve to one observable runtime setup.")
        vectors = [row.scores for row in controls]
        digest = behaviour_digest(vectors)
        if digest != behaviour_digest([row.scores for row in repeat]):
            raise ValueError("The current setup changed score bits across candidate order or batch shape.")
        band = float(explicit_band) if explicit_band is not None else float(baseline.lead_noise_band or 0.0)
        band_source = "explicit" if explicit_band is not None else "baseline_floor"
        leads = [sorted(row.scores, reverse=True)[0] - sorted(row.scores, reverse=True)[1] for row in fit]
        correct_flags = [row.best_idx == gold for row, gold in zip(fit, gold_idxs, strict=True)]
        conformal_info = None
        if target_error is not None:
            margin, conformal_info = fit_conformal_margin(
                leads,
                correct_flags,
                target_error=target_error,
                delta=delta,
                noise_band=band,
                multiple_testing=multiple_testing,
            )
        else:
            margin = confidence_margin_for_coverage(leads, coverage if coverage is not None else 0.68, noise_band=band)
        saved = replace(
            baseline, lead_noise_band=band, confidence_margin=margin, fingerprint=fingerprint,
            behaviour_digest=digest,
            verified_on=({key: fingerprint[key] for key in ("chip_family", "mlx_version", "macos_build")},),
        )
        verdicts = [saved.decide_pick(row.scores, fingerprint=fingerprint, behaviour_digest=digest).verdict for row in fit]
        answered = sum(verdict != "uncertain" for verdict in verdicts)
        hits = sum(verdict == gold for verdict, gold in zip(verdicts, gold_idxs, strict=True))
    else:
        if not all(
            isinstance(row, dict) and all(isinstance(row.get(k), str) for k in ("id", "context", "query", "output"))
            and row["id"] and type(row.get("is_faithful")) is bool for row in rows
        ):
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
        fingerprint = controls[0].fingerprint if controls else None
        if fingerprint is None or any(row.fingerprint != fingerprint for row in [*controls, *repeat]):
            raise ValueError("Control inputs must resolve to one observable prefill setup.")
        _check_fit_fingerprints(fit, fingerprint, allow_default_short_prefill=True)
        vectors = [row.scores for row in controls]
        digest = behaviour_digest(vectors)
        if digest != behaviour_digest([row.scores for row in repeat]):
            raise ValueError("The current setup changed score bits between batch shapes. Fix that before fitting.")
        threshold = fit_score_threshold([row.score for row in fit], labels, metric="macro_f1")
        band = float(explicit_band) if explicit_band is not None else float(baseline.noise_band or 0.125)
        band_source = "explicit" if explicit_band is not None else "baseline_floor"
        distances = [abs(row.score - threshold) for row in fit]
        correct_flags = [(row.score >= threshold) == truth for row, truth in zip(fit, labels, strict=True)]
        conformal_info = None
        if target_error is not None:
            margin, conformal_info = fit_conformal_margin(
                distances,
                correct_flags,
                target_error=target_error,
                delta=delta,
                noise_band=band,
                multiple_testing=multiple_testing,
            )
        else:
            margin = confidence_margin_for_coverage(distances, coverage if coverage is not None else 0.75, noise_band=band)
        saved = replace(
            baseline, threshold=threshold, noise_band=band, confidence_margin=margin, fingerprint=fingerprint,
            behaviour_digest=digest, verified_on=({key: fingerprint[key] for key in ("chip_family", "mlx_version", "macos_build")},),
        )
        verdicts = [saved.decide(row.score, fingerprint=fingerprint, behaviour_digest=digest).verdict for row in fit]
        answered = sum(verdict != "uncertain" for verdict in verdicts)
        hits = sum(verdict == ("yes" if truth else "no") for verdict, truth in zip(verdicts, labels, strict=True))

    fit_record: dict[str, Any] = {
        "dataset": "caller-supplied", "split": "fit", "date": date.today().isoformat(), "n": len(fit),
        "ids_sha256": sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        "coverage": answered / len(fit), "accuracy_on_answered": hits / answered if answered else None,
        "flips": 0, "noise_band_source": band_source, "behaviour_scores": vectors,
    }
    if conformal_info is not None:
        fit_record["conformal_risk"] = conformal_info
    saved = replace(saved, fit_record=fit_record)
    _write_json_atomic(args.output, saved.to_dict())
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
                kev_b_kw = {"prompt_first": True} if bool(getattr(args, "prompt_first", False)) else {}
                kev = Kev08bMlxBackend(
                    kev_dir if has_local else None,
                    quant_mode=args.kev_quant,
                    batch_docs=args.batch_docs,
                    **kev_b_kw,
                )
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


def _cmd_check_constraints(args: argparse.Namespace) -> int:
    from .constraints import filter_or_rank_candidates

    base_scores = (
        [float(x.strip()) for x in args.scores.split(",") if x.strip()]
        if getattr(args, "scores", None)
        else None
    )
    res = filter_or_rank_candidates(args.prompt, list(args.candidates), base_scores=base_scores)
    payload = {
        "constraints_detected": res["constraints_detected"],
        "passthrough": res["passthrough"],
        "best_idx": res["best_idx"],
        "ranked_indices": list(res["ranked_indices"]),
        "passing_indices": list(res["passing_indices"]),
        "failing_indices": list(res["failing_indices"]),
        "adjusted_scores": list(res["adjusted_scores"]),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _load_json_or_jsonl(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    return json.loads(raw)


def _cmd_review_queue(args: argparse.Namespace) -> int:
    from .review_queue import ReviewQueueProfile, triage_review_queue

    rows = _load_json_or_jsonl(args.input)
    if not isinstance(rows, list):
        raise ValueError("review-queue --input must contain a JSON list or JSONL records")
    prof = ReviewQueueProfile.from_json(args.profile) if args.profile is not None else None
    summary = triage_review_queue(rows, profile=prof)
    payload = {
        "summary": {
            "total": summary.total_records,
            "reviewed_count": summary.reviewed_count,
            "accepted_count": summary.accepted_count,
            "hard_trigger_count": summary.hard_trigger_count,
            "conformal_safe_accept_count": summary.conformal_safe_accept_count,
            "review_rate": summary.review_rate,
            "mode": summary.mode,
        },
        "decisions": [
            {
                "record_id": d.record_id,
                "escalate": d.escalate,
                "hard_trigger": d.hard_trigger,
                "priority_score": float(d.priority_score),
                "risk_probability": float(d.risk_probability),
                "worst_field": d.worst_field,
                "reasons": list(d.reasons),
            }
            for d in summary.decisions
        ],
    }
    if args.output is not None:
        _write_json_atomic(args.output, payload)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_route_fewshot(args: argparse.Namespace) -> int:
    import numpy as np
    from .fewshot_router import FewShotPrototypeRouter

    train_rows = _load_json_or_jsonl(args.train_file)
    query_rows = _load_json_or_jsonl(args.query_file)
    labels = [str(r["label"]) for r in train_rows]
    vecs = np.asarray([r["vector"] for r in train_rows], dtype=np.float32)
    q_vecs = np.asarray(
        [r["vector"] if isinstance(r, Mapping) else r for r in query_rows],
        dtype=np.float32,
    )
    q_texts = [
        str(r.get("text", "")) if isinstance(r, Mapping) else ""
        for r in query_rows
    ]
    has_texts = any(bool(t) for t in q_texts)
    router = FewShotPrototypeRouter(
        mrl_dim=None,
        croq_alpha=float(args.alpha),
        enable_hygiene=has_texts,
    )
    router.fit(vecs, labels)
    if getattr(args, "dev_file", None) is not None:
        dev_rows = _load_json_or_jsonl(args.dev_file)
        dev_labels = [str(r["label"]) for r in dev_rows]
        dev_vecs = np.asarray([r["vector"] for r in dev_rows], dtype=np.float32)
        dev_texts = [str(r.get("text", "")) if isinstance(r, Mapping) else "" for r in dev_rows]
        has_dev_texts = any(bool(t) for t in dev_texts)
        router.calibrate(
            dev_vecs,
            dev_labels,
            dev_texts=dev_texts if has_dev_texts else None,
            croq_alpha=float(args.alpha),
        )
    decisions = router.predict_croq(q_vecs, texts=q_texts if has_texts else None)
    payload = [
        {
            "mode": d.mode,
            "status": d.status,
            "label": d.predicted_label,
            "top1_label": d.top1_label,
            "is_oos": d.status != "ok",
            "conformal_set": list(d.conformal_set),
            "top1_prob": float(d.top1_prob),
            "max_cosine": float(d.max_cosine),
            "oos_reason": d.oos_reason,
        }
        for d in decisions
    ]
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_detect_packets(args: argparse.Namespace) -> int:
    from .packet_detector import detect_packet_boundaries

    data = _load_json_or_jsonl(args.input)
    pages = data["pages"] if isinstance(data, Mapping) and "pages" in data else data
    if not isinstance(pages, list):
        raise ValueError("detect-packets --input must be a list of page texts or {pages: [...]}")
    dec = detect_packet_boundaries([str(p) for p in pages])
    payload = {
        "is_packet": dec.is_packet,
        "score": float(dec.score),
        "cohesive_guard": dec.cohesive_guard,
        "candidates": [
            {
                "page_index": c.page_index,
                "kind": c.kind,
                "score": float(c.score),
                "detail": c.detail,
            }
            for c in dec.candidates
        ],
        "min_lex_cos": dec.min_lex_cos,
        "max_lex_drop": dec.max_lex_drop,
    }
    if args.output is not None:
        _write_json_atomic(args.output, payload)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_triage_tail(args: argparse.Namespace) -> int:
    from .tail_triage import TailClusterItem, triage_tail_items

    rows = _load_json_or_jsonl(args.input)
    items = [
        TailClusterItem(
            item_id=str(r.get("id", r.get("item_id", f"item-{i}"))),
            body_text=str(r.get("body_text", r.get("text", ""))),
            structural_text=str(r.get("structural_text", r.get("title", "") or "")),
            headers=tuple(r["headers"]) if isinstance(r.get("headers"), (list, tuple)) else ((str(r["header"]),) if r.get("header") else ()),
        )
        for i, r in enumerate(rows)
    ]
    report = triage_tail_items(items, similarity_threshold=float(args.similarity_threshold))
    payload = {
        "total_items": report.total_items,
        "num_clusters": report.cluster_count,
        "report_digest": report.report_digest,
        "clusters": [
            {
                "cluster_id": c.cluster_id,
                "medoid_item_id": c.medoid_item_id,
                "size": c.item_count,
                "item_ids": list(c.item_ids),
                "top_keywords": [kw.term for kw in c.body_keywords[:5]],
                "structural_keywords": [kw.term for kw in c.structural_keywords[:5]],
            }
            for c in report.clusters
        ],
    }
    if args.output is not None:
        _write_json_atomic(args.output, payload)
    print(json.dumps(payload, indent=2))
    return 0


def _hash_trigram_encode(texts: Sequence[str], dim: int = 256) -> Any:
    import hashlib
    import numpy as np

    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, raw in enumerate(texts):
        s = f"  {str(raw).lower().strip()}  "
        for i in range(max(0, len(s) - 2)):
            tri = s[i : i + 3].encode("utf-8")
            h = int.from_bytes(hashlib.blake2b(tri, digest_size=4).digest(), "little")
            mat[row_idx, h % dim] += 1.0 if ((h >> 16) & 1) == 0 else -1.0
        norm = float(np.linalg.norm(mat[row_idx]))
        if norm > 0.0:
            mat[row_idx] /= norm
    return mat


def _cmd_route_labels(args: argparse.Namespace) -> int:
    from .label_router import LabelRetrievalChoice, load_clinc_retrieval_router

    embedder_kind = str(getattr(args, "embedder", "eg2"))
    if embedder_kind == "clinc":
        router = load_clinc_retrieval_router(embedder_mode="cpu")
        labels = list(router.labels)
    else:
        raw_labels = _load_json_or_jsonl(args.labels)
        labels = []
        label_texts: list[str] = []
        for item in raw_labels:
            if isinstance(item, str):
                labels.append(item)
                label_texts.append(item)
            elif isinstance(item, Mapping):
                lbl = str(item.get("label", ""))
                desc = str(item.get("description", ""))
                labels.append(lbl)
                label_texts.append(f"{lbl}: {desc}" if desc else lbl)
        if embedder_kind == "hash":
            enc_q = _hash_trigram_encode
            enc_l = _hash_trigram_encode
        else:
            from fast_embeddinggemma_2 import FastEmbeddingGemma2

            eng = FastEmbeddingGemma2(mode="cpu")
            enc_q = lambda xs: eng.encode_query(list(xs))  # noqa: E731
            enc_l = lambda xs: eng.encode_document(list(xs))  # noqa: E731
        router = LabelRetrievalChoice(
            labels,
            encode_queries=enc_q,
            encode_labels=enc_l,
            label_texts=label_texts,
            k=int(args.top_k),
        )
    cand_idx, maxsim = router.retrieve([args.query])
    import numpy as np

    q_vec = np.asarray(router._encode_queries([args.query]), dtype=np.float32)
    q_vec = q_vec / np.maximum(np.linalg.norm(q_vec, axis=1, keepdims=True), 1e-12)
    sims_row = (q_vec @ router._label_vecs.T)[0]
    out = [
        {
            "label": router.labels[int(idx)],
            "similarity": float(sims_row[int(idx)]),
            "max_similarity": float(maxsim[0]),
        }
        for idx in cand_idx[0]
    ]
    print(json.dumps(out, indent=2))
    return 0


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
    sc.add_argument("--behaviour-digest", help="32-case determinism fixture SHA-256 digest for runtime verification")
    sc.add_argument("--answer", help="Candidate answer to check against --state and --question")
    sc.add_argument("--kev-quant", choices=("auto", "w8", "w4", "bf16"), default="auto")
    sc.add_argument("--prompt-first", action="store_true", help="Opt-in shared-prefix prompt-first ordering for Kev & GenRM RAGTruth (fs-xzgh)")
    sc.add_argument("--json", action="store_true")
    sc.set_defaults(func=_cmd_score)

    vf = sub.add_parser("verify", help="Verify ANE ComputePlan, B=1 vs batched parity, and scoring sanity")
    vf.add_argument("--backend", choices=("all", "laya-ane", "kev-0.8b", "genrm", "reward-model"))
    vf.add_argument("--artifacts-dir", default=None)
    vf.add_argument("--laya-dir", default=None)
    vf.add_argument("--kev-dir", default=None)
    vf.add_argument("--kev-quant", choices=("auto", "w8", "w4", "bf16"), default="auto")
    vf.add_argument("--determinism", action="store_true", help="Check grouped and shuffled singleton scores")
    vf.add_argument(
        "--fixture",
        choices=("auto", "v1", "v2"),
        default="auto",
        help="GenRM determinism fixture version (default: auto)",
    )
    vf.add_argument("--json", action="store_true")
    vf.add_argument("--profile", metavar="PATH", help="Profile to verify, defaulting to the shipped profile")
    vf.add_argument("--write-profile", type=Path, help="Write a certified profile after exact parity passes")
    vf.add_argument("--batch-size", type=int, default=1, help="GenRM batch size used for the check")
    vf.add_argument("--qwen-model-dir", type=Path)
    vf.add_argument("--reward-model-dir", type=Path)
    vf.set_defaults(func=_cmd_verify)

    rt = sub.add_parser("refit", help="Fit a groundedness, preference, or Kev two-level temperature profile on local labelled JSONL")
    rt.add_argument("--backend", choices=("genrm", "reward-model", "kev"), default="genrm")
    rt.add_argument("--fit-file", type=Path, required=True)
    rt.add_argument("--output", type=Path, required=True)
    rt.add_argument("--qwen-model-dir", type=Path)
    rt.add_argument("--reward-model-dir", type=Path)
    rt.add_argument("--model-id", default="kev", help="Model ID for --backend kev CalibrationProfile (default: kev)")
    rt.add_argument("--task-key", default="multi_type", help="Task key for --backend kev CalibrationProfile (default: multi_type)")
    rt.add_argument("--soft-weight", type=float, default=0.5, help="Soft-target blend weight in [0, 1] for --backend kev (default: 0.5)")
    rt.add_argument("--min-type-samples", type=int, default=10, help="Minimum samples per qtype for --backend kev (default: 10)")
    rt.add_argument("--from-probs", action="store_true", help="Treat scores field as probabilities instead of logits for --backend kev")
    rt.add_argument("--noise-band", type=float, default=None, help="Override cross-setup noise band floor")
    rt.add_argument("--coverage", type=float, default=None, help="Target answered fraction on fit split")
    rt.add_argument("--target-error", type=float, default=None, help="Conformal PAC upper-bound target error")
    rt.add_argument("--delta", type=float, default=0.05, help="Failure probability delta for --target-error")
    rt.add_argument(
        "--multiple-testing",
        choices=("bonferroni", "dkw", "legacy_unadjusted"),
        default="bonferroni",
        help="Multiple-testing PAC control for --target-error (default: bonferroni; dkw uses Massart-DKW ratio UCB)",
    )
    rt.set_defaults(func=_cmd_refit)

    bn = sub.add_parser("bench", help="Benchmark ANE, Hetero, and/or MLX throughput on synthetic typed queries")
    bn.add_argument("--backend", choices=("all", "laya-ane", "laya-hetero", "kev-0.8b"), default="all")
    bn.add_argument("--n", type=int, default=24)
    bn.add_argument("--batch-docs", type=int, default=8)
    bn.add_argument("--artifacts-dir", default=None)
    bn.add_argument("--laya-dir", default=None)
    bn.add_argument("--kev-dir", default=None)
    bn.add_argument("--kev-quant", choices=("auto", "w8", "w4", "bf16"), default="auto")
    bn.add_argument("--prompt-first", action="store_true", help="Opt-in shared-prefix prompt-first ordering for Kev benchmarks (fs-xzgh)")
    bn.set_defaults(func=_cmd_bench)

    cc = sub.add_parser("check-constraints", help="Deterministic CPU Precise-IF constraint verification & candidate ranking")
    cc.add_argument("--prompt", required=True, help="Instruction prompt with explicit formatting/count/keyword constraints")
    cc.add_argument("--candidate", dest="candidates", action="append", required=True, help="Candidate response (repeatable)")
    cc.add_argument("--scores", default=None, help="Optional comma-separated base scores aligned with --candidate")
    cc.set_defaults(func=_cmd_check_constraints)

    rq = sub.add_parser("review-queue", help="Pure-CPU ExtractConf logprob + structural-conflict review queue triage")
    rq.add_argument("--input", type=Path, required=True, help="JSON/JSONL file of extracted candidate records")
    rq.add_argument("--profile", type=Path, default=None, help="Optional ReviewQueueProfile JSON")
    rq.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    rq.set_defaults(func=_cmd_review_queue)

    fsr = sub.add_parser("route-fewshot", help="Few-shot prototype routing + multi-signal OOS gating + CROQ schema routing")
    fsr.add_argument("--train-file", type=Path, required=True, help="JSON file with labeled support embeddings {label, vector}")
    fsr.add_argument("--dev-file", type=Path, default=None, help="Optional JSON/JSONL dev file ({label, vector, text?}) for temperature, OOS, and CROQ calibration")
    fsr.add_argument("--query-file", type=Path, required=True, help="JSON file with query embeddings (list of vectors or {id, vector, text})")
    fsr.add_argument("--alpha", type=float, default=0.10, help="CROQ conformal miscoverage level (default: 0.10)")
    fsr.set_defaults(func=_cmd_route_fewshot)

    pd = sub.add_parser("detect-packets", help="Zero-GPU multi-document packet boundary detection across OCR/PDF pages")
    pd.add_argument("--input", type=Path, required=True, help="JSON file containing list of page strings or {pages: [...]}")
    pd.add_argument("--output", type=Path, default=None)
    pd.set_defaults(func=_cmd_detect_packets)

    tt = sub.add_parser("triage-tail", help="Deterministic non-chaining tail clustering & c-TF-IDF explanation triage")
    tt.add_argument("--input", type=Path, required=True, help="JSON/JSONL file of {id, text, title?, header?} items")
    tt.add_argument("--similarity-threshold", type=float, default=0.35)
    tt.add_argument("--output", type=Path, default=None)
    tt.set_defaults(func=_cmd_triage_tail)

    lr = sub.add_parser("route-labels", help="Zero-shot large-taxonomy label retrieval router")
    lr.add_argument("--labels", type=Path, required=True, help="JSON list of label strings or {label, description} objects")
    lr.add_argument("--query", required=True, help="Input text to route to top-k taxonomy labels")
    lr.add_argument("--top-k", type=int, default=5)
    lr.add_argument(
        "--embedder",
        choices=("eg2", "hash", "clinc"),
        default="eg2",
        help="Embedding backend for label retrieval: eg2 (default, CPU), hash (lightweight char-trigram), or clinc",
    )
    lr.set_defaults(func=_cmd_route_labels)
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
